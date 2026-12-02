"""Core reusable CellGemma two-stage inference engine for Osteogenesis Imperfecta (OI) studies.

Implements the exact Google DeepMind CellGemma (`google/cellgemma-e4b`) prompt format,
Apple Silicon MPS / CUDA / CPU loading, RDKit SMILES canonicalization, custom
single-cell / pseudobulk baseline normalization, and Stage 2 ExpressionDecoder
reconstruction across all 13 pretrained decoders.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import safetensors.torch
import torch
from huggingface_hub import hf_hub_download
from rdkit import Chem
from rdkit.Chem import Descriptors
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = os.environ.get("CELLGEMMA_MODEL_ID", "google/cellgemma-e4b")

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

SUPPORTED_DECODERS = (
    "dong",
    "emeraldbay",
    "hepg2",
    "jurkat",
    "k562",
    "l1000",
    "norman",
    "parse",
    "rpe1",
    "sciplex",
    "tahoe",
    "tisch",
    "vcc",
)


class ExpressionDecoder(nn.Module):
    """Dataset-specific Stage 2 MLP reconstructing continuous residual deltas."""

    def __init__(self, input_dim: int, hidden_dims: list[int], max_exp_arg: float = 88.0):
        super().__init__()
        self.input_dim = input_dim
        self.max_exp_arg = max_exp_arg
        self.bn0 = nn.BatchNorm1d(input_dim + 1)
        layers: list[nn.Module] = [self.bn0]
        d = input_dim + 1
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(self, features: torch.Tensor, control_expression: torch.Tensor) -> torch.Tensor:
        eps = 1e-6
        ctrl = control_expression.view(-1, 1)
        x = self.mlp(torch.cat([features, ctrl], dim=1))
        ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
        exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
        neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
        return torch.where(x > 0, x, neg_delta) + eps


def canonicalize_smiles(smiles: str) -> tuple[str, dict[str, float]]:
    """Validate and canonicalize SMILES with RDKit and return physicochemical descriptors."""
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError(f"Invalid SMILES string: {smiles!r}")
    canon = Chem.MolToSmiles(mol, canonical=True)
    props = {
        "mw": round(float(Descriptors.MolWt(mol)), 2),
        "clogp": round(float(Descriptors.MolLogP(mol)), 3),
        "tpsa": round(float(Descriptors.TPSA(mol)), 2),
        "hbd": int(Descriptors.NumHDonors(mol)),
        "hba": int(Descriptors.NumHAcceptors(mol)),
        "rot_bonds": int(Descriptors.NumRotatableBonds(mol)),
        "heavy_atoms": int(mol.GetNumHeavyAtoms()),
    }
    return canon, props


def format_drug_perturbation(drug_name: str, smiles: str, concentration_um: float) -> str:
    """Format a small-molecule perturbation block per CellGemma Best Practices."""
    canon, _ = canonicalize_smiles(smiles)
    safe_name = re.sub(r"[^A-Za-z0-9 \-()_/+.,]", "", drug_name).strip()
    return f"Drug name: {safe_name}\nDrug SMILES: {canon}\nConcentration: {concentration_um} uM"


def format_crispr_perturbation(gene_symbol: str, kg_sentences: dict[str, str]) -> str:
    """Format a genetic knockdown perturbation block using kg_sentences.json."""
    sym = gene_symbol.strip().upper()
    if sym not in kg_sentences:
        raise KeyError(f"Gene {sym!r} not found in kg_sentences.json")
    return f"Gene knockdown: {kg_sentences[sym].strip()}"


def format_cytokine_perturbation(gene_symbol: str, kg_sentences: dict[str, str]) -> str:
    """Format a cytokine perturbation block (`GENE` + KG sentence) per Best Practices."""
    sym = gene_symbol.strip().upper()
    if sym not in kg_sentences:
        raise KeyError(f"Cytokine gene {sym!r} not found in kg_sentences.json")
    return f"{sym} {kg_sentences[sym].strip()}"


def format_combo_perturbation(blocks: list[str]) -> str:
    """Concatenate multiple perturbation blocks sequentially per Best Practices."""
    return "\n".join(b.strip() for b in blocks if b.strip())


def top_genes_sentence(vec: np.ndarray, genes: list[str], k: int = 1000) -> str:
    """Format the top-k expressed genes (> 0), highest first, as a cell sentence."""
    order = np.argsort(vec)[::-1]
    ranked = [genes[int(i)] for i in order if vec[int(i)] > 0][:k]
    return " ".join(ranked)


def normalize_to_target_sum(
    expr_by_gene: dict[str, float],
    panel_genes: list[str],
    target_sum: float,
    already_log1p: bool = False,
) -> np.ndarray:
    """Align an expression profile to a decoder gene panel with library-size normalization + log1p."""
    raw = np.zeros(len(panel_genes), dtype=np.float64)
    upper_map = {k.upper(): float(v) for k, v in expr_by_gene.items()}
    for i, g in enumerate(panel_genes):
        val = upper_map.get(g.upper(), 0.0)
        if val > 0:
            raw[i] = np.expm1(val) if already_log1p else val
    total = float(raw.sum())
    if total <= 0:
        raise ValueError("Expression profile has zero total counts on the target gene panel.")
    scaled = raw * (target_sum / total)
    return np.log1p(scaled).astype(np.float32)


class CellGemmaLocalRunner:
    """Manages CellGemma E4B weights, decoders, control baselines, and deterministic/sampled runs."""

    def __init__(self, model_id: str = MODEL_ID, load_llm: bool = True):
        self.model_id = model_id
        self.device, self.dtype = self._select_device()
        self.controls_all: dict[str, Any] = self._load_hf_json("controls_sample.json")
        self.kg: dict[str, str] = self._load_hf_json("kg_sentences.json")
        self.decoders: dict[str, tuple[ExpressionDecoder, dict[str, float], list[str]]] = {}
        self.tokenizer = None
        self.model = None
        if load_llm:
            self.load_llm()

    @staticmethod
    def _select_device() -> tuple[str, torch.dtype]:
        if torch.cuda.is_available():
            return "cuda", torch.bfloat16
        if torch.backends.mps.is_available():
            return "mps", torch.bfloat16
        return "cpu", torch.float32

    @staticmethod
    def _load_hf_json(filename: str) -> Any:
        path = hf_hub_download(MODEL_ID, filename, local_files_only=False)
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    def load_llm(self) -> None:
        if self.model is not None and self.tokenizer is not None:
            return
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        if self.device == "mps":
            try:
                model = AutoModelForCausalLM.from_pretrained(
                    self.model_id,
                    dtype=self.dtype,
                    low_cpu_mem_usage=True,
                    attn_implementation="eager",
                ).to("mps")
            except Exception:
                self.dtype = torch.float16
                model = AutoModelForCausalLM.from_pretrained(
                    self.model_id,
                    dtype=self.dtype,
                    low_cpu_mem_usage=True,
                    attn_implementation="eager",
                ).to("mps")
        elif self.device == "cuda":
            model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                dtype=self.dtype,
                low_cpu_mem_usage=True,
            ).to("cuda")
        else:
            model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                dtype=self.dtype,
                low_cpu_mem_usage=True,
            )
        self.model = model.eval()

    def get_decoder(self, dataset: str) -> tuple[ExpressionDecoder, dict[str, float], list[str]]:
        if dataset not in SUPPORTED_DECODERS:
            raise ValueError(f"Unsupported decoder {dataset!r}; choose from {SUPPORTED_DECODERS}")
        if dataset not in self.decoders:
            cfg = self._load_hf_json(f"decoders/{dataset}/config.json")
            dec = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
            weights_path = hf_hub_download(self.model_id, f"decoders/{dataset}/model.safetensors")
            dec.load_state_dict(safetensors.torch.load_file(weights_path))
            dec.eval()
            raw_deltas = self._load_hf_json(f"decoders/{dataset}/mean_delta_global.json")
            mean_deltas = {k.upper(): float(v) for k, v in raw_deltas.items()}
            # Use controls_sample gene order when available; otherwise deterministic sorted panel
            if dataset in self.controls_all:
                genes = [g.upper() for g in self.controls_all[dataset]["genes"]]
            else:
                genes = sorted(mean_deltas.keys())
            self.decoders[dataset] = (dec, mean_deltas, genes)
        return self.decoders[dataset]

    def get_builtin_control(self, dataset: str, cell_idx: int) -> tuple[list[str], np.ndarray, np.ndarray, str]:
        if dataset not in self.controls_all:
            raise ValueError(f"Dataset {dataset!r} has no built-in cells in controls_sample.json")
        _, mean_deltas, genes = self.get_decoder(dataset)
        cell = self.controls_all[dataset]["cells"][cell_idx]
        ctrl_expr = np.array(cell["expression"], dtype=np.float32)
        mean_vec = np.array([mean_deltas.get(g, 0.0) for g in genes], dtype=np.float32)
        baseline = np.maximum(0.0, ctrl_expr + mean_vec)
        return genes, ctrl_expr, baseline, str(cell["cell_id"])

    def build_custom_control(
        self,
        dataset: str,
        expr_by_gene: dict[str, float],
        target_sum: float = 1543.0,
        already_log1p: bool = False,
    ) -> tuple[list[str], np.ndarray, np.ndarray]:
        _, mean_deltas, genes = self.get_decoder(dataset)
        ctrl_expr = normalize_to_target_sum(expr_by_gene, genes, target_sum=target_sum, already_log1p=already_log1p)
        mean_vec = np.array([mean_deltas.get(g, 0.0) for g in genes], dtype=np.float32)
        baseline = np.maximum(0.0, ctrl_expr + mean_vec)
        return genes, ctrl_expr, baseline

    @staticmethod
    def build_prompt(perturbation_text: str, genes: list[str], ctrl_expr: np.ndarray, baseline: np.ndarray) -> str:
        return (
            f"{PREAMBLE}\n\n{perturbation_text.strip()}\n\n"
            f"Source: {top_genes_sentence(ctrl_expr, genes, k=1000)}\n\n"
            f"Mean Global prediction: {top_genes_sentence(baseline, genes, k=1000)}\n"
            "Target: "
        )

    def generate_raw(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_new_tokens: int = 1024,
        seed: int | None = 42,
    ) -> tuple[str, dict[str, Any]]:
        assert self.model is not None and self.tokenizer is not None
        if seed is not None:
            torch.manual_seed(seed)
        formatted = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"
        inputs = self.tokenizer(formatted, return_tensors="pt", add_special_tokens=False).to(self.device)
        prompt_tokens = int(inputs["input_ids"].shape[1])
        eot_id = self.tokenizer.convert_tokens_to_ids("<turn|>")
        do_sample = temperature > 0.01
        gen_kwargs: dict[str, Any] = dict(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=[self.tokenizer.eos_token_id, eot_id],
        )
        if do_sample:
            gen_kwargs["temperature"] = float(temperature)
        t0 = time.perf_counter()
        with torch.no_grad():
            outputs = self.model.generate(**gen_kwargs)
        elapsed = time.perf_counter() - t0
        gen_ids = outputs[0, prompt_tokens:]
        n_gen_tokens = int(gen_ids.shape[0])
        hit_eos = int(gen_ids[-1].item()) in (self.tokenizer.eos_token_id, eot_id) if n_gen_tokens > 0 else False
        raw_text = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        meta = {
            "prompt_tokens": prompt_tokens,
            "generated_tokens": n_gen_tokens,
            "elapsed_s": round(elapsed, 2),
            "tok_per_s": round(n_gen_tokens / max(1e-3, elapsed), 2),
            "hit_eos": hit_eos,
            "is_truncated": not hit_eos and n_gen_tokens >= max_new_tokens,
        }
        return raw_text, meta

    @staticmethod
    def parse_genes(raw_text: str, gene_to_idx: dict[str, int]) -> tuple[list[str], list[str], list[tuple[str, int]]]:
        up: list[str] = []
        down: list[str] = []
        ordered: list[tuple[str, int]] = []
        seen: set[str] = set()
        for tok in raw_text.split():
            if len(tok) < 2 or tok[0] not in ("+", "-"):
                continue
            sym = tok[1:].upper()
            if sym in gene_to_idx and sym not in seen:
                seen.add(sym)
                if tok[0] == "+":
                    up.append(sym)
                    ordered.append(("+" + sym, len(up)))
                else:
                    down.append(sym)
                    ordered.append(("-" + sym, len(down)))
        return up, down, ordered

    def reconstruct(
        self,
        dataset: str,
        raw_text: str,
        ctrl_expr: np.ndarray,
        baseline: np.ndarray,
        is_truncated: bool = False,
    ) -> dict[str, Any]:
        decoder, _, genes = self.get_decoder(dataset)
        g2i = {g: i for i, g in enumerate(genes)}
        up, down, ordered = self.parse_genes(raw_text, g2i)
        residual_vec = np.zeros_like(baseline, dtype=np.float32)
        if up or down:
            task_oh = [0.0] * 7 + [1.0]
            eff_up = float(max(len(up), 550) if is_truncated else len(up))
            eff_dn = float(max(len(down), 550) if is_truncated else len(down))
            feats, ctrl_vals, idxs = [], [], []
            for is_up, g_list in ((1.0, up), (0.0, down)):
                for rank, g in enumerate(g_list):
                    idx = g2i[g]
                    feats.append([is_up, float(rank), eff_up, eff_dn] + task_oh)
                    ctrl_vals.append(float(baseline[idx]))
                    idxs.append(idx)
            with torch.no_grad():
                deltas = decoder(
                    torch.tensor(feats, dtype=torch.float32),
                    torch.tensor(ctrl_vals, dtype=torch.float32),
                )
            residual_vec[idxs] = deltas.cpu().numpy().flatten()
        pred_expr = baseline + residual_vec
        pred_lfc = pred_expr - ctrl_expr
        return {
            "genes": genes,
            "up_genes": up,
            "down_genes": down,
            "ordered_tokens": ordered,
            "residual_vec": residual_vec,
            "pred_expr": pred_expr,
            "pred_lfc": pred_lfc,
        }

    def predict(
        self,
        dataset: str,
        perturbation_text: str,
        genes: list[str],
        ctrl_expr: np.ndarray,
        baseline: np.ndarray,
        temperature: float = 0.7,
        max_new_tokens: int = 1024,
        seed: int | None = 42,
    ) -> dict[str, Any]:
        prompt = self.build_prompt(perturbation_text, genes, ctrl_expr, baseline)
        raw_text, gen_meta = self.generate_raw(
            prompt, temperature=temperature, max_new_tokens=max_new_tokens, seed=seed
        )
        recon = self.reconstruct(
            dataset=dataset,
            raw_text=raw_text,
            ctrl_expr=ctrl_expr,
            baseline=baseline,
            is_truncated=gen_meta["is_truncated"],
        )
        recon["raw_text"] = raw_text
        recon["gen_meta"] = gen_meta
        return recon
