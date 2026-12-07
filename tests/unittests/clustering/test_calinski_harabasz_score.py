# Copyright The Lightning team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import pytest
import torch
from sklearn.metrics import calinski_harabasz_score as sklearn_calinski_harabasz_score

from torchmetrics.clustering.calinski_harabasz_score import CalinskiHarabaszScore
from torchmetrics.functional.clustering.calinski_harabasz_score import calinski_harabasz_score
from unittests._helpers import seed_all
from unittests._helpers.testers import MetricTester
from unittests.clustering._inputs import _single_target_intrinsic1, _single_target_intrinsic2

seed_all(42)


@pytest.mark.parametrize(
    ("data", "labels"),
    [
        (_single_target_intrinsic1.data, _single_target_intrinsic1.labels),
        (_single_target_intrinsic2.data, _single_target_intrinsic2.labels),
    ],
)
class TestCalinskiHarabaszScore(MetricTester):
    """Test class for `CalinskiHarabaszScore` metric."""

    atol = 1e-5

    @pytest.mark.parametrize("ddp", [pytest.param(True, marks=pytest.mark.DDP), False])
    def test_calinski_harabasz_score(self, data, labels, ddp):
        """Test class implementation of metric."""
        self.run_class_metric_test(
            ddp=ddp,
            preds=data,
            target=labels,
            metric_class=CalinskiHarabaszScore,
            reference_metric=sklearn_calinski_harabasz_score,
        )

    def test_calinski_harabasz_score_functional(self, data, labels):
        """Test functional implementation of metric."""
        self.run_functional_metric_test(
            preds=data,
            target=labels,
            metric_functional=calinski_harabasz_score,
            reference_metric=sklearn_calinski_harabasz_score,
        )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_calinski_harabasz_score_low_precision_data(dtype):
    """Check that large half precision embeddings do not overflow the dispersion sums."""
    generator = torch.Generator().manual_seed(42)
    labels = torch.arange(5000) % 5
    data = torch.randn(5000, 256, generator=generator) + torch.randn(5, 256, generator=generator)[labels]
    data = data.to(dtype)
    expected = sklearn_calinski_harabasz_score(data.double().numpy(), labels.numpy())

    assert torch.allclose(calinski_harabasz_score(data, labels).double(), torch.tensor(expected, dtype=torch.float64))
    metric = CalinskiHarabaszScore()
    metric.update(data, labels)
    assert torch.allclose(metric.compute().double(), torch.tensor(expected, dtype=torch.float64))
