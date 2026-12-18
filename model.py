"""model.py - code shared by the notebook (training) and app.py (live app).

Contains: the face-embedding network, MTCNN detection + alignment, head-pose
estimation and a helper that turns face crops into 512-number embeddings.
"""
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IMG = 112          # every face is resized to 112 x 112 pixels
EMB_DIM = 512      # a face becomes a list of 512 numbers

# Where the 5 landmarks (eyes, nose, mouth corners) should land in a 112x112 face.
ARC_TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                         [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)


def get_device():
    """Use the M1 GPU (MPS) when available, else CUDA, else CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ----------------------------------------------------------------- the network
class BasicBlock(nn.Module):
    """Two 3x3 convolutions plus a skip connection (the ResNet idea)."""

    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.short = None
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + (x if self.short is None else self.short(x)))


class FaceNet(nn.Module):
    """Small ResNet trained from scratch. Input: 3x112x112. Output: 512 numbers of length 1."""

    def __init__(self, emb_dim=EMB_DIM):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 32, 3, 2, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU())  # 56x56
        cfg = [(32, 32, 1), (32, 64, 2), (64, 128, 2), (128, 256, 2)]                                   # 56,28,14,7
        layers = []
        for cin, cout, stride in cfg:
            layers += [BasicBlock(cin, cout, stride), BasicBlock(cout, cout, 1)]
        self.body = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.BatchNorm2d(256), nn.Flatten(), nn.Dropout(0.3),
                                  nn.Linear(256 * 7 * 7, emb_dim), nn.BatchNorm1d(emb_dim))

    def forward(self, x):
        return F.normalize(self.head(self.body(self.stem(x))), dim=1)


def make_model(backbone="inception"):
    if backbone == "inception":
        from facenet_pytorch import InceptionResnetV1
        return InceptionResnetV1(pretrained=None, classify=False)   # random weights, nothing downloaded
    return FaceNet()



def load_model(path, device):
    ckpt = torch.load(path, map_location="cpu")
    model = make_model(ckpt.get("backbone", "resnet"))
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt


# ------------------------------------------------------------------ embeddings
def to_tensor(imgs):
    """(N,112,112,3) uint8 RGB numpy -> float tensor (N,3,112,112) in [-1, 1]."""
    x = torch.from_numpy(np.ascontiguousarray(imgs)).permute(0, 3, 1, 2).float()
    return (x / 255.0 - 0.5) / 0.5


@torch.no_grad()
def embed(model, imgs, device, bs=256):
    """Face crops -> numpy array (N,512). Averages the face and its mirror image."""
    model.eval()
    out = []
    for i in range(0, len(imgs), bs):
        x = to_tensor(imgs[i:i + bs]).to(device)
        e = F.normalize(model(x) + model(x.flip(3)), dim=1)
        out.append(e.cpu())
    return torch.cat(out).numpy()


# ------------------------------------------------- detection and alignment
class FaceDetector:
    """MTCNN wrapper (3 small networks: P-Net, R-Net, O-Net). Finds faces + 5 landmarks."""

    def __init__(self, device="cpu", min_face=40):
        from facenet_pytorch import MTCNN
        self.mtcnn = MTCNN(keep_all=True, post_process=False, device=device, min_face_size=min_face)

    def detect(self, img_rgb, max_side=480, min_prob=0.9):
        """Return (box, landmarks(5,2), prob) of the largest face, or None."""
        h, w = img_rgb.shape[:2]
        s = min(1.0, max_side / max(h, w))
        small = cv2.resize(img_rgb, (int(w * s), int(h * s))) if s < 1 else img_rgb
        boxes, probs, pts = self.mtcnn.detect(small, landmarks=True)
        if boxes is None:
            return None
        i = int(np.argmax([(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]))
        if probs[i] is None or probs[i] < min_prob:
            return None
        return np.asarray(boxes[i]) / s, np.asarray(pts[i]) / s, float(probs[i])


def align_face(img_rgb, landmarks):
    """Rotate / scale / crop so eyes, nose and mouth sit at fixed places in a 112x112 image."""
    M, _ = cv2.estimateAffinePartial2D(np.asarray(landmarks, np.float32), ARC_TEMPLATE, method=cv2.LMEDS)
    if M is None:
        return None
    return cv2.warpAffine(img_rgb, M, (IMG, IMG), flags=cv2.INTER_LINEAR)


def center_crop(img_rgb, frac=0.6):
    """Fallback when MTCNN finds no face: crop the middle of the image."""
    h, w = img_rgb.shape[:2]
    s = int(min(h, w) * frac)
    y, x = (h - s) // 2, (w - s) // 2
    return cv2.resize(img_rgb[y:y + s, x:x + s], (IMG, IMG))


def head_pose(pts):
    """Rough head turn from the 5 landmarks.
    yaw   < 0 : nose points left in the image,  > 0 : right
    pitch      : nose position between eyes and mouth (smaller = looking up)."""
    le, re, nose, lm, rm = [np.asarray(p, float) for p in pts]
    eye_c, mouth_c = (le + re) / 2, (lm + rm) / 2
    yaw = (nose[0] - eye_c[0]) / (np.linalg.norm(re - le) + 1e-6)
    pitch = (nose[1] - eye_c[1]) / (mouth_c[1] - eye_c[1] + 1e-6)
    return float(yaw), float(pitch)
