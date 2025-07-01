
import torch
from torch.utils import tensorboard

try:
    from typing import Literal
except ImportError:
    from typing_extensions import Literal

import matplotlib.pyplot as plt

class TensorBoardLogger:
    def __init__(
        self,
        writer: tensorboard.writer.SummaryWriter,
        mode: Literal["classification", "regression"],
    ):
        self.writer = writer
        self.mode = mode
        self.loss_type = "BCE" if mode == "classification" else "MSE"

    def log_loss(self, loss: torch.Tensor, split: str, epoch: int):
        self.writer.add_scalar(f"{split} error / {self.loss_type}", loss, epoch)
        self.writer.flush()

    def add_figure(
        self,
        y_true: torch.Tensor,
        y_pred: torch.Tensor,
        epoch: int,
        plot_name: str,
        uncertainty=None,
    ):
        if self.mode == "classification":
            self.log_PR_curve(y_true, y_pred, epoch, plot_name)
        elif self.mode == "regression":
            self.log_scatter_curve(
                y_true, y_pred, epoch, plot_name, uncertainty=uncertainty
            )
        else:
            raise ValueError(f'Logging mode "{self.mode}" not supported.')
        pass
        self.writer.flush()

    def log_PR_curve(self, y_true, y_pred, epoch, plot_name):
        self.writer.add_pr_curve(
            plot_name,
            y_true,
            y_pred.view(y_true.shape),
            global_step=epoch,
        )

    def log_scatter_curve(self, x, y, epoch, plot_name, uncertainty=None):
        fig = self.create_joint_plot(x, y, uncertainty=uncertainty)
        self.writer.add_figure(plot_name, fig, global_step=epoch)

    @staticmethod
    def create_joint_plot(x, y, uncertainty=None):
        x = x.detach().cpu().numpy().flatten()
        y = y.detach().cpu().numpy().flatten()
        fig, ax = plt.subplots(figsize=(8, 8))

        if uncertainty is not None:
            ax.scatter(x, y, c=uncertainty)
        else:
            ax.scatter(x, y)
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-0.01, 1.01)
        ax.set_xlabel("Experimental values")
        ax.set_ylabel("Predicted values")
        return fig
