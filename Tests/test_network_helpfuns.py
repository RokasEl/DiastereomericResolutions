from unittest import TestCase

import numpy as np
import torch

from DiastereomericResolutions.main import network_helpfuns as nhf


class TestRobustLosses(TestCase):
    def testRobustL1Loss(self):
        output, log_std, target = [torch.tensor(0)] * 3
        self.assertEqual(nhf.RobustL1Loss(output, log_std, target), 0)

        output = torch.zeros(2)
        log_std = torch.zeros(2)
        target = torch.ones(2)
        self.assertAlmostEqual(
            nhf.RobustL1Loss(output, log_std, target).mean().item(), np.sqrt(2)
        )

        output = torch.zeros(2)
        log_std = torch.ones(2)
        target = torch.ones(2)
        expected_out = np.sqrt(2) / np.e + 1
        self.assertAlmostEqual(
            nhf.RobustL1Loss(output, log_std, target).mean().item(), expected_out
        )

    def testRobustL2Loss(self):
        output, log_std, target = [torch.tensor(0)] * 3
        self.assertEqual(nhf.RobustL2Loss(output, log_std, target), 0)

        output = torch.zeros(2)
        log_std = torch.zeros(2)
        target = torch.ones(2)
        self.assertAlmostEqual(
            nhf.RobustL2Loss(output, log_std, target).mean().item(), 0.5
        )

        output = torch.zeros(2)
        log_std = torch.ones(2)
        target = torch.ones(2) * 2
        expected_out = 2 / np.e**2 + 1
        self.assertAlmostEqual(
            nhf.RobustL2Loss(output, log_std, target).mean().item(), expected_out
        )
