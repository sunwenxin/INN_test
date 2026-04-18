import math
import traceback
from pathlib import Path

import numpy as np
import torch
from scipy.stats import multivariate_normal

from .INN_nets import (
    INN_revnet,
    INN_ac,
    INN_glow,
    INN_iaf,
    INN_nice,
    INN_iresnet,
    INN_realnvp,
)


class Gaussian:
    """Adapter around scipy's multivariate normal."""

    def __init__(self, mean, cov):
        self.mean = np.asarray(mean, dtype=float).reshape(-1)
        self.cov = np.asarray(cov, dtype=float)
        self.rv = multivariate_normal(mean=self.mean, cov=self.cov, allow_singular=False)

    def sample(self, num):
        samples = self.rv.rvs(size=num)
        return np.asarray(samples, dtype=float).reshape(num, -1)

    def ln_p(self, x):
        x = np.asarray(x, dtype=float)
        return self.rv.logpdf(x)


class INN_G:
    """Trainer / evaluator with checkpoint save/load support and robust fail-safe training."""

    def __init__(
        self,
        nods,
        a_f,
        terms=2000,
        lam=0.0,
        lr=1e-3,
        coeff=0.9,
        residual_scale=0.9,
        inverse_iters=60,
        inverse_tol=1e-8,
        batch_size=512,
        use_mix=False,
        exact_logdet=True,
        verbose=True,
        name="nice",
        device="auto",
    ):
        self.lr = lr
        self.lam = lam
        self.nods = nods
        self.a_f = a_f
        self.terms = terms
        self.coeff = coeff
        self.residual_scale = residual_scale
        self.inverse_iters = inverse_iters
        self.inverse_tol = inverse_tol
        self.batch_size = batch_size
        self.use_mix = use_mix
        self.exact_logdet = exact_logdet
        self.verbose = verbose
        self.name = name
        self.device = self._resolve_device(device)
        self.device_str = str(self.device)

        self.mod = None
        self.mean = None
        self.std = None
        self.dim = None
        self.loss_history = []
        self.G = None
        self.optimizer = None

        self.stop_reason = "not_started"
        self.stop_step = -1
        self.latest_valid_checkpoint = None
        self.trained_model_mirror_path = None
        self.last_exception = ""

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _resolve_device(device="auto"):
        if isinstance(device, torch.device):
            dev = device
        else:
            dev_str = str(device).lower() if device is not None else "auto"
            if dev_str == "auto":
                dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            elif dev_str == "cuda":
                dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            else:
                dev = torch.device(dev_str)
        if dev.type == "cuda" and not torch.cuda.is_available():
            dev = torch.device("cpu")
        return dev

    def _move_model_to_device(self):
        if self.mod is not None:
            self.mod = self.mod.to(self.device)

    def _prepare_numpy(self, x):
        return np.c_[x].astype("float32")

    def _normalize(self, x):
        return ((x - self.mean) / self.std).astype("float32")

    def _log_base_density(self, z):
        return -0.5 * torch.sum(z * z, dim=1) - 0.5 * self.dim * math.log(2.0 * math.pi)

    def _build_network(self, dim):
        model_name = self.name.lower()
        if model_name == "revnet":
            return INN_revnet(self.nods, self.a_f, dim)
        elif model_name == "ac":
            return INN_ac(self.nods, self.a_f, dim)
        elif model_name == "glow":
            return INN_glow(self.nods, self.a_f, dim)
        elif model_name == "iaf":
            return INN_iaf(self.nods, self.a_f, dim)
        elif model_name == "nice":
            return INN_nice(self.nods, self.a_f, dim)
        elif model_name == "iresnet":
            return INN_iresnet(
                self.nods,
                self.a_f,
                dim,
                coeff=self.coeff,
                residual_scale=self.residual_scale,
                inverse_iters=self.inverse_iters,
                inverse_tol=self.inverse_tol,
                use_mix=self.use_mix,
                exact_logdet=self.exact_logdet,
            )
        elif model_name == "realnvp":
            return INN_realnvp(self.nods, self.a_f, dim)
        else:
            raise ValueError(f"Unsupported model name: {self.name}")

    def _fit_gaussian_from_normalized_tensor(self, x_tensor):
        """Fit Gaussian on latent codes; return True if valid.

        Only the latent codes are needed here, so call self.mod(x_tensor) instead of
        forward_J(x_tensor). This avoids exact-logdet/autograd issues during checkpoint
        saving and keeps train/test aligned around the latest valid model file.
        """
        if self.mod is None:
            return False
        try:
            was_training = self.mod.training
            self.mod.eval()
            with torch.no_grad():
                y = self.mod(x_tensor)
            if not torch.isfinite(y).all():
                return False
            var = torch.mean(torch.square(y))
            if (not torch.isfinite(var)) or float(var.detach().cpu().item()) <= 0.0:
                return False
            self.G = Gaussian(np.zeros([1, self.dim]), float(var.detach().cpu().numpy()) * np.eye(self.dim))
            return True
        except Exception:
            return False
        finally:
            if self.mod is not None:
                self.mod.train(was_training if 'was_training' in locals() else True)

    def _cleanup_old_checkpoint_files(self, checkpoint_dir: Path):
        """Keep only the newest public checkpoint artifacts."""
        if checkpoint_dir is None:
            return
        try:
            patterns = [
                "checkpoint_step_*.pt",
                "*_emergency.pt",
                "crash_step_*.pt",
                "nan_step_*.pt",
                "train_end.pt",
                "initial_emergency.pt",
            ]
            for pattern in patterns:
                for old_path in checkpoint_dir.glob(pattern):
                    try:
                        old_path.unlink()
                    except Exception:
                        pass
        except Exception:
            pass

    def _save_valid_backup(self, checkpoint_dir: Path, step: int, x_tensor):
        """Save one rotating step checkpoint + latest_valid.pt + trained_model.pt."""
        if checkpoint_dir is None or self.mod is None:
            return None
        try:
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            if not self._fit_gaussian_from_normalized_tensor(x_tensor):
                return None

            self._cleanup_old_checkpoint_files(checkpoint_dir)
            step_path = checkpoint_dir / f"checkpoint_step_{int(step):06d}.pt"
            latest_path = checkpoint_dir / "latest_valid.pt"
            mirror_path = checkpoint_dir.parent / "trained_model.pt"
            self.save_checkpoint(step_path)
            self.save_checkpoint(latest_path)
            self.save_checkpoint(mirror_path)
            self.latest_valid_checkpoint = str(latest_path)
            self.trained_model_mirror_path = str(mirror_path)
            return str(step_path)
        except Exception:
            return None

    def _save_emergency_checkpoint(self, checkpoint_dir: Path, tag: str = "emergency"):
        return None

    def _restore_latest_valid(self):
        if not self.latest_valid_checkpoint:
            return False
        try:
            restored = self.load_checkpoint(self.latest_valid_checkpoint, map_location=self.device, device=str(self.device))
            self.__dict__.update(restored.__dict__)
            self.latest_valid_checkpoint = restored.latest_valid_checkpoint or self.latest_valid_checkpoint
            return True
        except Exception:
            return False

    def _install_gaussian_fallback(self):
        if self.dim is None:
            return False
        try:
            self.G = Gaussian(np.zeros([1, self.dim]), np.eye(self.dim, dtype=np.float64))
            return True
        except Exception:
            return False

    def _record_exception(self, e: Exception, step: int):
        self.stop_reason = f"exception:{type(e).__name__}"
        self.stop_step = step
        self.last_exception = "".join(traceback.format_exception_only(type(e), e)).strip()
        if self.verbose:
            print(f"[train_likelihood] stopped at step {step} due to {type(e).__name__}: {e}")

    # ------------------------------------------------------------------
    # training / inference
    # ------------------------------------------------------------------
    def train_likelihood(
        self,
        x,
        checkpoint_dir=None,
        checkpoint_interval: int = 100,
        stop_on_nan: bool = True,
    ):
        x = self._prepare_numpy(x)
        self.mean = np.mean(x, axis=0).astype("float32")
        self.std = (np.std(x, axis=0) + 1e-8).astype("float32")
        x = self._normalize(x)

        n, m = x.shape
        self.dim = m
        x = torch.from_numpy(x).float().to(self.device)

        self.mod = self._build_network(m)
        self._move_model_to_device()
        self.optimizer = torch.optim.Adam(self.mod.parameters(), lr=self.lr, weight_decay=self.lam)
        self.loss_history = []
        self.stop_reason = "finished"
        self.stop_step = self.terms
        self.latest_valid_checkpoint = None
        self.trained_model_mirror_path = None
        self.last_exception = ""

        if checkpoint_dir is not None:
            checkpoint_dir = Path(checkpoint_dir)
            checkpoint_dir.mkdir(parents=True, exist_ok=True)

        bs = min(self.batch_size, n)

        # Save an initial usable backup if possible.
        if checkpoint_dir is not None:
            self._save_valid_backup(checkpoint_dir, 0, x)

        for i in range(self.terms):
            try:
                idx = torch.randint(0, n, (bs,), device=self.device)
                xb = x[idx]

                self.mod.train()
                y, logdet = self.mod.forward_J(xb)
                logpz = self._log_base_density(y)
                logpx = logpz + logdet
                result = -torch.mean(logpx)

                loss_value = float(result.detach().cpu().item()) if torch.isfinite(result) else float("nan")
                self.loss_history.append(loss_value)

                if self.verbose and (i % 100 == 0):
                    print(f"{i}:{loss_value:.6f}")

                if not torch.isfinite(result):
                    self.stop_reason = "nan_loss"
                    self.stop_step = i
                    if checkpoint_dir is not None:
                        saved = self._save_valid_backup(checkpoint_dir, i, x)
                        if saved is None:
                            self._restore_latest_valid()
                    if stop_on_nan:
                        break
                    else:
                        continue

                self.optimizer.zero_grad(set_to_none=True)
                result.backward()
                torch.nn.utils.clip_grad_norm_(self.mod.parameters(), 5.0)
                self.optimizer.step()

                if checkpoint_dir is not None and ((i + 1) % checkpoint_interval == 0):
                    self._save_valid_backup(checkpoint_dir, i + 1, x)

            except Exception as e:
                self._record_exception(e, i)
                if checkpoint_dir is not None:
                    self._save_valid_backup(checkpoint_dir, i, x)
                self._restore_latest_valid()
                break

        # Final Gaussian fitting / fallback: never raise here.
        try:
            ok = self._fit_gaussian_from_normalized_tensor(x)
        except Exception as e:
            ok = False
            if not self.last_exception:
                self.last_exception = "".join(traceback.format_exception_only(type(e), e)).strip()

        if not ok:
            restored = self._restore_latest_valid()
            if restored:
                self.stop_reason = self.stop_reason + "|restored_latest_valid"
            else:
                self._install_gaussian_fallback()
                self.stop_reason = self.stop_reason + "|gaussian_fallback"

        # Last attempt to leave one final checkpoint behind.
        if checkpoint_dir is not None:
            if self.G is not None:
                self._save_valid_backup(checkpoint_dir, max(int(self.stop_step), 0), x)

        return self

    def ln_p(self, x):
        if self.mod is None:
            raise RuntimeError("Model is not available. Training may have failed before initialization.")
        if self.G is None:
            self._install_gaussian_fallback()
        x = self._prepare_numpy(x)
        x = self._normalize(x)
        x = torch.from_numpy(x).float().to(self.device)
        was_training = self.mod.training
        self.mod.eval()
        try:
            with torch.enable_grad():
                y, logdet = self.mod.forward_J(x)
                logpz = self.G.ln_p(y.detach().cpu().numpy())
                logpx = logpz + logdet.detach().cpu().numpy()
            return logpx
        finally:
            self.mod.train(was_training)

    def nll(self, x):
        return -self.ln_p(x)

    def p(self, x):
        return np.exp(self.ln_p(x))

    def sample(self, num):
        if self.mod is None:
            raise RuntimeError("Model is not available. Training may have failed before initialization.")
        if self.G is None:
            self._install_gaussian_fallback()
        y = self.G.sample(num)
        y = y.astype("float32")
        y = torch.from_numpy(y).float().to(self.device)
        with torch.no_grad():
            x = self.mod.inverse(y)
        x = x.detach().cpu().numpy()
        x = x * self.std + self.mean
        return x

    def x2z(self, x):
        if self.mod is None:
            raise RuntimeError("Model is not available. Training may have failed before initialization.")
        x = self._prepare_numpy(x)
        x = self._normalize(x)
        x = torch.from_numpy(x).float().to(self.device)
        with torch.no_grad():
            y = self.mod(x)
        return y.detach().cpu().numpy()

    # ------------------------------------------------------------------
    # checkpointing
    # ------------------------------------------------------------------
    def export_checkpoint(self):
        if self.mod is None:
            raise RuntimeError("Model has not been trained yet.")
        payload = {
            "name": self.name,
            "nods": self.nods,
            "a_f": self.a_f,
            "terms": self.terms,
            "lr": self.lr,
            "lam": self.lam,
            "coeff": self.coeff,
            "residual_scale": self.residual_scale,
            "inverse_iters": self.inverse_iters,
            "inverse_tol": self.inverse_tol,
            "batch_size": self.batch_size,
            "use_mix": self.use_mix,
            "exact_logdet": self.exact_logdet,
            "verbose": self.verbose,
            "device": self.device_str,
            "dim": self.dim,
            "mean": None if self.mean is None else np.asarray(self.mean, dtype=np.float32),
            "std": None if self.std is None else np.asarray(self.std, dtype=np.float32),
            "loss_history": np.asarray(self.loss_history, dtype=np.float64),
            "stop_reason": self.stop_reason,
            "stop_step": self.stop_step,
            "latest_valid_checkpoint": self.latest_valid_checkpoint,
            "trained_model_mirror_path": self.trained_model_mirror_path,
            "last_exception": self.last_exception,
            "state_dict": self.mod.state_dict(),
            "gaussian_mean": None if self.G is None else np.asarray(self.G.mean, dtype=np.float64),
            "gaussian_cov": None if self.G is None else np.asarray(self.G.cov, dtype=np.float64),
        }
        return payload

    def save_checkpoint(self, path):
        payload = self.export_checkpoint()
        torch.save(payload, path)

    @classmethod
    def load_checkpoint(cls, path, map_location=None, device="auto"):
        target_device = cls._resolve_device(device if map_location is None else map_location)
        payload = torch.load(path, map_location=target_device, weights_only=False)

        obj = cls(
            payload["nods"],
            payload["a_f"],
            terms=payload.get("terms", 2000),
            lam=payload.get("lam", 0.0),
            lr=payload.get("lr", 1e-3),
            coeff=payload.get("coeff", 0.9),
            residual_scale=payload.get("residual_scale", 0.9),
            inverse_iters=payload.get("inverse_iters", 60),
            inverse_tol=payload.get("inverse_tol", 1e-8),
            batch_size=payload.get("batch_size", 512),
            use_mix=payload.get("use_mix", False),
            exact_logdet=payload.get("exact_logdet", True),
            verbose=payload.get("verbose", False),
            name=payload.get("name", "nice"),
            device=str(target_device),
        )

        obj.dim = payload["dim"]
        obj.mean = None if payload.get("mean") is None else np.asarray(payload["mean"], dtype=np.float32)
        obj.std = None if payload.get("std") is None else np.asarray(payload["std"], dtype=np.float32)
        obj.loss_history = np.asarray(payload.get("loss_history", []), dtype=np.float64)
        obj.stop_reason = payload.get("stop_reason", "loaded")
        obj.stop_step = int(payload.get("stop_step", -1))
        obj.latest_valid_checkpoint = payload.get("latest_valid_checkpoint", None)
        obj.trained_model_mirror_path = payload.get("trained_model_mirror_path", None)
        obj.last_exception = payload.get("last_exception", "")

        obj.device = target_device
        obj.device_str = str(target_device)
        obj.mod = obj._build_network(obj.dim)
        obj._move_model_to_device()
        obj.mod.load_state_dict(payload["state_dict"])
        obj.mod.eval()

        g_mean = payload.get("gaussian_mean", None)
        g_cov = payload.get("gaussian_cov", None)
        if g_mean is not None and g_cov is not None:
            obj.G = Gaussian(np.asarray(g_mean, dtype=np.float64), np.asarray(g_cov, dtype=np.float64))
        else:
            obj.G = None

        return obj

    def load_into_self(self, path, map_location=None):
        obj = self.load_checkpoint(path, map_location=map_location, device=str(self.device))
        self.__dict__.update(obj.__dict__)
        return self
