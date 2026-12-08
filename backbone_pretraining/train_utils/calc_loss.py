import math
import torch
import torch.nn as nn

from timm.loss import LabelSmoothingCrossEntropy


class OverallLoss(nn.Module):
    def __init__(self, args):
        super(OverallLoss, self).__init__()

        if args.ls:
            self.criterion = LabelSmoothingCrossEntropy(args.smoothing)
        else:
            self.criterion = torch.nn.CrossEntropyLoss()

    def forward(self, output, targets):
        loss = self.criterion(output, targets)

        assert math.isfinite(loss), f'Loss is not finite: {loss}, stopping training'

        return output, loss
