# evaluators/cirr_evaluator.py

from typing import Dict, List, Tuple

import torch
from evaluators.tirg_evaluator import SimpleEvaluator


class CIRREvaluator(SimpleEvaluator):
    """
    CIRR evaluator for global Recall only.

    It computes:
        recall_@1
        recall_@5
        recall_@10
        recall_@50

    It does NOT compute:
        recall_subset_@1
        recall_subset_@2
        recall_subset_@3
    """

    def __init__(self, models, dataloaders, top_k=(1, 5, 10, 50)):
        super().__init__(models, dataloaders, top_k)
        self.top_k = top_k if isinstance(top_k, tuple) else tuple(
            int(k) for k in str(top_k).split(",")
        )
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def evaluate(self, epoch):
        """
        Returns:
            all_results: dict, e.g.
                {
                    "recall_@1": 0.123,
                    "recall_@5": 0.456,
                    "recall_@10": 0.567,
                    "recall_@50": 0.789,
                }
            recall_calculator: None
        """

        all_test_features, all_test_img_ids = self.extract_test_features_and_attributes()

        (
            _all_original_query_features,
            all_composed_query_features,
            all_target_img_ids,
            all_ref_img_ids,
        ) = self.extract_query_features_and_attributes()

        all_results = self._calculate_cirr_recall(
            query_features=all_composed_query_features,
            gallery_features=all_test_features,
            gallery_img_ids=all_test_img_ids,
            target_img_ids=all_target_img_ids,
            ref_img_ids=all_ref_img_ids,
        )

        print(all_results)
        return all_results, None

    def _calculate_cirr_recall(
        self,
        query_features: torch.Tensor,
        gallery_features: torch.Tensor,
        gallery_img_ids: List[str],
        target_img_ids: List[str],
        ref_img_ids: List[str],
    ) -> Dict[str, float]:
        """
        Args:
            query_features:
                Tensor, shape = [num_queries, dim]
            gallery_features:
                Tensor, shape = [num_gallery, dim]
            gallery_img_ids:
                image ids in gallery order
            target_img_ids:
                target_hard image id for each query
            ref_img_ids:
                reference image id for each query

        Returns:
            recall dict.
        """

        query_features = query_features.to(self.device)
        gallery_features = gallery_features.to(self.device)

        gallery_img_ids = [str(x) for x in gallery_img_ids]
        target_img_ids = [str(x) for x in target_img_ids]
        ref_img_ids = [str(x) for x in ref_img_ids]

        img_id_to_gallery_idx = {
            img_id: idx for idx, img_id in enumerate(gallery_img_ids)
        }

        # Similarity: [num_queries, num_gallery]
        similarity = query_features @ gallery_features.t()

        # Exclude reference image from retrieval candidates.
        # This follows CIR evaluation convention and is consistent with the original repo.
        for query_idx, ref_id in enumerate(ref_img_ids):
            ref_gallery_idx = img_id_to_gallery_idx.get(ref_id, None)
            if ref_gallery_idx is not None:
                similarity[query_idx, ref_gallery_idx] = -1e9

        max_k = max(self.top_k)
        _, topk_indices = similarity.topk(k=max_k, dim=1)

        results = {}

        for k in self.top_k:
            correct = 0

            for query_idx in range(topk_indices.size(0)):
                retrieved_indices = topk_indices[query_idx, :k].tolist()
                retrieved_img_ids = [gallery_img_ids[i] for i in retrieved_indices]

                if target_img_ids[query_idx] in retrieved_img_ids:
                    correct += 1

            results[f"recall_@{k}"] = correct / len(target_img_ids)

        return results