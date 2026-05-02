import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Any, List, Tuple, Union
from torch.utils.data import DataLoader
from scipy import stats

from loguru import logger
from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, recall_score, roc_auc_score, confusion_matrix, balanced_accuracy_score
from src.utils.enums import Space, TrainingMode, NineClassesLabel

from geoopt.manifolds import PoincareBall

class Evaluator:
    def __init__(
        self, 
        device: torch.device, 
        space: Space,
        training_mode: TrainingMode,
        hyp_c: float,
        k_list: List[int] = [1, 2, 4, 8, 16, 32]
    ):
        self.device = device
        self.space = space
        self.training_mode = training_mode
        self.hyp_c = hyp_c
        self.k_list = k_list

    @torch.no_grad()
    def run(self, model: nn.Module, loader: DataLoader, loss_fn: nn.Module) -> Dict[str, Any]:
        model.eval()

        all_outputs = []
        all_targets = []
        total_loss = 0.0
        n_samples = 0

        for batch in loader:
            # Unpack batch
            if isinstance(batch, (list, tuple)):
                x, targets = batch[0], batch[1]
            else:
                x = batch["img"]
                targets = batch["label"]

            if isinstance(x, list):
                x = x[0] # only use the first view
            
            x = x.to(self.device)
            targets = targets.to(self.device)

            outputs = model(x)

            if self.training_mode == TrainingMode.SUPERVISED:
                out = outputs['logits']
                loss,_ = loss_fn(out, targets)

            elif self.training_mode == TrainingMode.CONTRASTIVE:
                out = outputs['embeddings']
                # Recall@1 is the target in validation stage
                loss = torch.tensor(0.0).to(self.device) # Placeholder

            else:
                raise NotImplementedError(f"Evaluation run not implemented for TrainingMode:{self.training_mode}")
            
            
            bs = x.size(0)
            total_loss += loss.item() * bs
            n_samples += bs

            all_outputs.append(out)
            all_targets.append(targets)

        avg_loss = total_loss / n_samples
        eval_metrics = {"eval/loss": avg_loss}
        # concatenate
        all_outputs = torch.cat(all_outputs)
        all_targets = torch.cat(all_targets)
        

        if self.training_mode == TrainingMode.SUPERVISED:
            sup_metrics = self._evaluate_supervised_batch(all_outputs, all_targets)
            eval_metrics.update(sup_metrics)
        else:
            cont_metrics = self._evaluate_contrastive_batch(all_outputs, all_targets)
            eval_metrics.update(cont_metrics)

        return eval_metrics

    def _evaluate_supervised_batch(self, logits, target)-> Dict[str, Any]:

        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(logits, dim=1)

        y_true = target.cpu().numpy()
        y_pred = preds.cpu().numpy()
        y_prob = probs.cpu().numpy()

        metrics = self._compute_per_class_metrics(y_true, y_pred)
        metrics.update(self._compute_global_metrics(y_true, y_prob))

        # Add raw data for WandB plotting
        metrics["raw_y_true"] = y_true
        metrics["raw_y_pred"] = y_pred
        
        return metrics

    def _evaluate_contrastive_batch(self, embeddings, targets) -> Dict[str, Any]:
        # num_classes = len(NineClassesLabel.class_ids()) # Not compatible with OCTMNIST 
        unique_labels = torch.unique(targets)
        num_classes = int(unique_labels.max().item() + 1)
        
        # print(f" [DEBUG]: Number of classes found in the evaluation stage: {num_classes}")

        y_true = targets.cpu().numpy()

        metrics = {}
        
        # Calculate accuracy for different K values
        for k in self.k_list:
            current_k = min(k,len(embeddings)-1)

            if current_k < 1:
                continue

            # compare embeddigns against themselves
            pred_indices, _ = self.knn_predict(
                queries=embeddings.to(self.device),
                bank=embeddings.to(self.device),
                bank_labels=targets.to(self.device),
                classes=num_classes,
                knn_k=current_k,
                knn_t=0.1,
                space=self.space,
                hyp_c=self.hyp_c,
                is_self_comparison=True
            )

            # Top1 class prediction
            top1_pred = pred_indices[:, 0].cpu().numpy()
            metrics[f"eval/knn_acc@{k}"] = accuracy_score(y_true, top1_pred)

        # Include raw recall
        recall_results = self._recall_dict(embeddings, targets, return_dict=True)
        metrics.update({f"eval/{k}": v for k, v in recall_results.items()})

        return metrics

    def _compute_per_class_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, prefix:str = "eval/") -> Dict[str, Any]:
        cm = confusion_matrix(y_true, y_pred, normalize="true")
        per_class_recall = recall_score(y_true, y_pred, average=None)

        return {
            f"{prefix}accuracy": accuracy_score(y_true, y_pred),
            f"{prefix}balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
            f"{prefix}f1_macro": f1_score(y_true, y_pred, average="macro"),
            f"{prefix}f1_weighted": f1_score(y_true, y_pred, average="weighted"),
            f"{prefix}recall_per_class": per_class_recall,
            f"{prefix}confusion_matrix": cm
        }

    def _compute_global_metrics(self, y_true: np.ndarray, y_prob: np.ndarray, prefix: str = "eval/") -> Dict[str, Any]:
        try:
            if len(np.unique(y_true)) < 2: # fast_dev_run mode
                return {"eval/roc_auc": 0.5}

            # Use all possible classes instead what it is present
            present_classes = np.arange(y_prob.shape[1]) 
            auc = roc_auc_score(y_true, y_prob, multi_class="ovr", labels=present_classes, average='macro')
        except Exception as e:
            logger.warning(f"AUC Calculation failed: {e}")
            auc = 0.0
        return {f"{prefix}roc_auc": auc}
    
    def _recall_dict(self, x_emb: torch.Tensor, y_labels: torch.Tensor, return_dict: bool = False) -> Union[float, Dict[str, float]]:
        x_emb = x_emb.to(self.device)
        
        # Compute Distance Matrix
        if self.space == Space.HYPERBOLIC:
            manifold = PoincareBall(c=self.hyp_c)
            # Result is [N, N]. Negative because .topk(largest=True) expects similarity.
            dist_m = -manifold.dist(x_emb.unsqueeze(1), x_emb.unsqueeze(0))

        elif self.space == Space.SPHERICAL:
            x_norm = nn.functional.normalize(x_emb, p=2, dim=1)
            dist_m = torch.mm(x_norm, x_norm.t())

        else: # Space.EUCLIDEAN
            dist_m = torch.mm(x_emb, x_emb.t())

        # Prevent self-matching (diagonal)
        dist_m.fill_diagonal_(-float('inf'))
        
        # Retrieve Top-K indices
        max_k = min(len(x_emb) - 1, max(self.k_list))
        _, topk_indices = dist_m.topk(max_k, dim=1, largest=True)
        
        # Compute Recall@K
        y_labels = y_labels.view(-1).cpu() 
        topk_labels = y_labels[topk_indices.cpu()] # [N, max_k]
        
        recall_results = {}
        for k in self.k_list:
            actual_k = min(k, topk_labels.size(1))
            if actual_k <= max_k:
                # Sliced neighbors: [N, actual_k]
                current_topk = topk_labels[:, :actual_k]
                
                # Ground truth labels expanded to match neighbors: [N, actual_k]
                gt_expanded = y_labels.view(-1, 1).expand(-1, actual_k)
                
                # Check for matches along the neighbor dimension
                correct = (gt_expanded == current_topk).any(dim=1)
                recall_results[f"recall@{k}"] = correct.float().mean().item()

        return recall_results if return_dict else recall_results.get("recall@1", 0.0)
    
    @staticmethod
    def knn_predict(
        queries: torch.Tensor, 
        bank: torch.Tensor, 
        bank_labels: torch.Tensor, 
        classes: int, 
        knn_k: int, 
        knn_t: float, 
        space: Space, 
        hyp_c: float = 1.0, 
        is_self_comparison: bool = True,
        chunk_size: int = 512
        ):

        num_queries = queries.size(0)
        max_label = bank_labels.max().item()
        actual_num_classes = max(classes, int(max_label + 1))
        
        # Accumulate scores for each chunk
        all_pred_scores = []

        # Manifold initialization
        if space == Space.HYPERBOLIC:
            manifold = PoincareBall(c=hyp_c)

        # Process in chunks to avoid OOM
        for i in range(0, num_queries, chunk_size):
            q_chunk = queries[i : i + chunk_size]
            
            # Compute Similarity Matrix
            if space == Space.HYPERBOLIC:
                dist = manifold.dist(q_chunk.unsqueeze(1), bank.unsqueeze(0))
                sim_matrix = -dist 

            elif space == Space.SPHERICAL:
                # Spherical Similarity = Cosine Similarity on Unit Sphere
                q_norm = nn.functional.normalize(q_chunk, p=2, dim=1)
                b_norm = nn.functional.normalize(bank, p=2, dim=1)
                sim_matrix = torch.mm(q_norm, b_norm.t())
            else:  # Space.EUCLIDEAN
                # Standard Euclidean uses dot product
                sim_matrix = torch.mm(q_chunk, bank.t())

            # Mask Diagonal (only if chunk overlaps with bank indices)
            if is_self_comparison:
                for j in range(q_chunk.size(0)):
                    global_idx = i + j
                    if global_idx < sim_matrix.size(1):
                        sim_matrix[j, global_idx] = -float('inf')

            # Get Top-K
            sim_weight, sim_indices = sim_matrix.topk(k=min(knn_k, sim_matrix.size(1)), dim=-1, largest=True)
            
            # Neighbor Voting
            bank_labels_expanded = bank_labels.view(1, -1).expand(q_chunk.size(0), -1)
            sim_labels = torch.gather(bank_labels_expanded, dim=-1, index=sim_indices)

            sim_weight = (sim_weight / knn_t).exp()

            # One-hot encoding for the chunk
            one_hot_label = torch.zeros(q_chunk.size(0) * sim_indices.size(1), actual_num_classes, device=queries.device)
            one_hot_label = one_hot_label.scatter(dim=-1, index=sim_labels.view(-1, 1), value=1.0)
            
            weighted_votes = one_hot_label.view(q_chunk.size(0), -1, actual_num_classes) * sim_weight.unsqueeze(dim=-1)
            chunk_pred_scores = torch.sum(weighted_votes, dim=1)
            
            all_pred_scores.append(chunk_pred_scores)

        # Combine all chunk scores
        pred_scores = torch.cat(all_pred_scores, dim=0)
        
        return pred_scores.argsort(dim=-1, descending=True), pred_scores

    @staticmethod
    def _perform_mann_whitney_tests(embs: np.ndarray, labels: np.ndarray) -> Dict[str, Any]:
        unique_classes = np.unique(labels)
        norms = np.linalg.norm(embs, axis=1)
        results = {}
        
        for c in unique_classes:
            pos_norms = norms[labels == c]
            neg_norms = norms[labels != c]
            if len(pos_norms) > 0 and len(neg_norms) > 0:
                _, p_val = stats.mannwhitneyu(pos_norms, neg_norms, alternative='two-sided')
                results[f"eval/stat_p_class_{c}"] = float(p_val)
        return results
    
    ## -----  FUNCTIONS FOR EVALUATING TEST DATASET -----
    def _compute_roc_auc_per_class(self, y_true: np.ndarray, y_prob: np.ndarray, prefix: str = "") -> Dict[str, Any]:
        """
        Calculates Per-Class ROC AUC.
        """
        metrics = {}
        try:
            n_classes = y_prob.shape[1]
            present_labels = np.unique(y_true)
            
            if len(present_labels) < 2:
                logger.warning("ROC AUC requires at least two classes in the ground truth.")
                return {f"{prefix}mean_roc_auc": 0.5}

            all_labels = np.arange(n_classes)
            per_class_auc = roc_auc_score(y_true, y_prob, multi_class="ovr", average=None, labels=all_labels)
            
            for i, auc_val in enumerate(per_class_auc):
                metrics[f"{prefix}roc_auc_class_{i}"] = float(auc_val)

            metrics[f"mean_roc_auc"] = float(np.mean(per_class_auc))

        except Exception as e:
            logger.error(f"Detailed ROC AUC calculation failed: {e}")
            metrics[f"{prefix}mean_roc_auc"] = 0.0
            
        return metrics
    
    @torch.no_grad()
    def evaluate_full_diagnostics(self, model: nn.Module, dataloader: DataLoader, training_mode: TrainingMode) -> Dict[str, Any]:
        logger.info(f"Executing full diagnostic for {self.space.name}...")

        logits, embs, labels = self._collect_results(model, dataloader)
        num_classes = int(torch.unique(labels).max().item() + 1)
        labels_np = labels.cpu().numpy()
        
        if training_mode in [TrainingMode.SUPERVISED, TrainingMode.SUPERVISED3D]:
            # Baseline logic: Use Softmax of logits for probabilities
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(logits, dim=1)

            probs_np = probs.cpu().numpy()
            preds_np = preds.cpu().numpy()          
            
            res_body = self._recall_dict(embs, labels, return_dict=True)
            recall_body = {f"body_{k}": v for k, v in res_body.items()} 
            res_head = self._recall_dict(logits, labels, return_dict=True)
            recall_head = {f"head_{k}": v for k,v in res_head.items()} 

            statistical_tests = self._perform_mann_whitney_tests(embs.cpu().numpy(), labels_np)
        else:
            # Contrastive logic: Use kNN for probabilities and predictions
            embs_dev = embs.to(self.device)
            labels_dev = labels.to(self.device)

            pred_indices, knn_scores = self.knn_predict(
                queries=embs_dev,
                bank=embs_dev,
                bank_labels=labels_dev,
                classes=num_classes,
                knn_k=20,
                knn_t=0.1,
                space=self.space,
                hyp_c=self.hyp_c,
                is_self_comparison=True 
            )

            # Normalize scores to get probabilities for ROC AUC
            knn_probs = knn_scores / (knn_scores.sum(dim=-1, keepdim=True) + 1e-8)
            
            probs_np = knn_probs.cpu().numpy().astype('float64')
            probs_np = probs_np / probs_np.sum(axis=1, keepdims=True) # Safety check: Force row-wise sum to be exactly 1.0
            preds_np = pred_indices[:, 0].cpu().numpy()
                  
            res_head = self._recall_dict(logits, labels, return_dict=True)
            recall_head = {f"head_{k}": v for k, v in res_head.items()}

            res_body = self._recall_dict(embs, labels, return_dict=True)
            recall_body = {f"body_{k}": v for k, v in res_body.items()}
        
            statistical_tests = self._perform_mann_whitney_tests(logits.cpu().numpy(), labels_np)

        roc_stats = self._compute_roc_auc_per_class(labels_np, probs_np, prefix="")
        class_stats = self._compute_per_class_metrics(labels_np, preds_np, prefix="")
        global_stats = self._compute_global_metrics(labels_np, probs_np, prefix="")
        return {
            **recall_head, 
            **recall_body,
            **global_stats,
            **class_stats,
            **roc_stats,
            **statistical_tests,
            "mean_roc_auc": roc_stats.get("mean_roc_auc"),
            "mean_f1_macro": class_stats.get("f1_macro"),
            "mean_f1_weighted": class_stats.get("f1_weighted"),
            "mean_accuracy": class_stats.get("accuracy"),
            "raw": {"embs": embs, "labels": labels, "logits": logits}
        }
    
    def _collect_results(self, model: nn.Module, dataloader: DataLoader) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        model.eval()
        all_logits, all_embs, all_targets = [], [], []

        for batch in dataloader:
            # Unpack batch
            if isinstance(batch, (list, tuple)):
                x, targets = batch[0], batch[1]
            else:
                x = batch["img"]
                targets = batch["label"]

            if isinstance(x, list): x = x[0]

            x = x.to(self.device)
            targets = targets.to(self.device)
                        
            outputs = model(x)
            all_logits.append(outputs['logits'].cpu())
            all_embs.append(outputs['embeddings'].cpu())
            all_targets.append(targets.cpu())

        return torch.cat(all_logits), torch.cat(all_embs), torch.cat(all_targets)
    
    def save_supervised_metrics(self, results: Dict[str, Any], path: str | Path):
        """
        Extracts the confusion matrix from results, normalizes it, and saves it.
        Only performs the save if the current space is EUCLIDEAN.
        """
        if self.space != Space.EUCLIDEAN:
            logger.info(f"Skipping supervised save: Current space is {self.space.name}, not EUCLIDEAN.")
            return

        if "confusion_matrix" not in results:
            logger.error("Confusion matrix not found in results dictionary.")
            return

        cm = results["confusion_matrix"]

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        np.save(path, cm)
        logger.success(f"Successfully saved normalized Euclidean supervised to {path}")

    ## ----- 3D DATA EVALUATING -----
    @torch.no_grad()
    def run3d(self, model: nn.Module, loader: DataLoader, loss_fn: nn.Module) -> Dict[str, Any]:
        if self.training_mode != TrainingMode.SUPERVISED3D and self.training_mode != TrainingMode.CONTRASTIVE3D:
            raise NotImplementedError(f"3D Eval not implemented for {self.training_mode}. Only valid for SUPERVISED3D")

        if self.training_mode == TrainingMode.CONTRASTIVE3D:
            # Do not evaluate on contrastive training mode (too much memory). Track training loss
            eval_metrics = {}
            return eval_metrics 
        
        model.eval()

        all_outputs = []
        all_targets = []
        total_loss = 0.0
        n_samples = 0

        for batch in loader:
            # Unpack batch
            images = batch['img'] 
            targets = batch["label"].to(self.device)

            # Parallelize: Process all volumes in the batch at once
            batch_logits = [
                model(vol.to(self.device, non_blocking=True))['logits'] 
                for vol in images
            ]

            all_logits = torch.cat(batch_logits, dim=0)
            loss, _ = loss_fn(all_logits, targets)
            
            bs = targets.size(0)
            total_loss += loss.item() * bs
            n_samples += bs

            all_outputs.append(all_logits.cpu())
            all_targets.append(targets.cpu())

        avg_loss = total_loss / n_samples if n_samples > 0 else 0.0
        eval_metrics = {"eval/loss": avg_loss}

        all_outputs = torch.cat(all_outputs)
        all_targets = torch.cat(all_targets)
        
        sup_metrics = self._evaluate_supervised_batch(all_outputs, all_targets)
        eval_metrics.update(sup_metrics)

        return eval_metrics
    
    @torch.no_grad()
    def evaluate_full_diagnostics3d(self, model: nn.Module, dataloader: DataLoader) -> Dict[str, Any]:
        """
        Full diagnostic for 3D volumes (SUPERVISED3D). 
        Ensures 1-to-1 mapping between pooled volume embeddings and patient labels.
        """
        logger.info(f"Executing full 3D diagnostic for {self.space.name}...")

        # Collect results ensuring 1 embedding per volume
        logits, embs, labels = self._collect_results3d(model, dataloader)
        
        num_classes = int(torch.unique(labels).max().item() + 1)
        labels_np = labels.cpu().numpy()
        
        # Classification metrics
        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(logits, dim=1)

        probs_np = probs.cpu().numpy()
        preds_np = preds.cpu().numpy()          
        
        # Recall Diagnostics
        # Compares volume embeddings against volume embeddings
        res_body = self._recall_dict(embs, labels, return_dict=True)
        recall_body = {f"body_{k}": v for k, v in res_body.items()} 
        
        # Compares volume logits against other volume logits
        res_head = self._recall_dict(logits, labels, return_dict=True)
        recall_head = {f"head_{k}": v for k, v in res_head.items()} 

        # Statistical Tests on pooled embeddings
        statistical_tests = self._perform_mann_whitney_tests(embs.cpu().numpy(), labels_np)

        # Global Metrics
        roc_stats = self._compute_roc_auc_per_class(labels_np, probs_np, prefix="")
        class_stats = self._compute_per_class_metrics(labels_np, preds_np, prefix="")
        global_stats = self._compute_global_metrics(labels_np, probs_np, prefix="")

        return {
            **recall_head, 
            **recall_body,
            **global_stats,
            **class_stats,
            **roc_stats,
            **statistical_tests,
            "raw": {"embs": embs, "labels": labels, "logits": logits}
        }

    def _collect_results3d(self, model: nn.Module, dataloader: DataLoader) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Handles the list-of-tensors output from volume_collate_fn.
        """
        model.eval()
        all_logits, all_embs, all_targets = [], [], []

        for batch in dataloader:
            images = batch['img']  # List of [Slices, C, H, W]
            targets = batch["label"] # [Batch_Size]

            for vol, target in zip(images, targets):
                vol = vol.to(self.device)
                output = model(vol)
                
                all_logits.append(output['logits'].cpu())
                all_embs.append(output['embeddings'].cpu())
                all_targets.append(target.view(1).cpu())

        return torch.cat(all_logits, dim=0), torch.cat(all_embs, dim=0), torch.cat(all_targets, dim=0)