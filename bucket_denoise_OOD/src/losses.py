# src/losses.py
import torch

class CharbonnierLoss(torch.nn.Module):
    def __init__(self, eps=1e-3):
        super().__init__()
        self.eps = eps
    def forward(self, pred, target):
        return torch.mean(torch.sqrt((pred - target)**2 + self.eps**2))

class PearsonCorrLoss(torch.nn.Module):
    def forward(self, pred, target, eps=1e-8):
        x = pred.squeeze(1)
        y = target.squeeze(1)
        x = x - x.mean(dim=-1, keepdim=True)
        y = y - y.mean(dim=-1, keepdim=True)
        num = (x * y).sum(dim=-1)
        den = torch.sqrt((x*x).sum(dim=-1) + eps) * torch.sqrt((y*y).sum(dim=-1) + eps)
        rho = num / (den + eps)
        return torch.mean(1.0 - rho)

class STFTLoss1D(torch.nn.Module):
    def __init__(self, win_lengths=(256,512,1024), hop_ratio=0.25):
        super().__init__()
        self.win_lengths = win_lengths
        self.hop_ratio = hop_ratio

    def _mag(self, x, n_fft, hop):
        w = torch.hann_window(n_fft, device=x.device)
        X = torch.stft(x, n_fft=n_fft, hop_length=hop, win_length=n_fft,
                       window=w, center=True, return_complex=True)
        return X.abs()

    def forward(self, pred, target):
        x = pred.squeeze(1)
        y = target.squeeze(1)
        loss = 0.0
        for w in self.win_lengths:
            hop = max(1, int(w * self.hop_ratio))
            loss = loss + torch.mean(torch.abs(self._mag(x, w, hop) - self._mag(y, w, hop)))
        return loss / len(self.win_lengths)
