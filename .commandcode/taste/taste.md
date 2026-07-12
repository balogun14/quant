# Communication
- Explain concepts in plain, everyday language without assuming finance/domain knowledge. Avoid academic jargon. Confidence: 0.80

# Workflow
- Use `uv` instead of `pip` for Python package management. Confidence: 0.85
- For free-tier API constraints: bulk-download data to CSV once, then replay locally for model training (zero API calls per tick). Confidence: 0.75
- Install PyTorch CUDA build by adding torch index to pyproject.toml with explicit sources, not via CLI flags. Confidence: 0.70

# Workflow
- When adding new features, preserve all existing code/setup — do not delete or modify the original files. Confidence: 0.70

# Git
- Never include a `Co-authored-by: CommandCodeBot <noreply@commandcode.ai>` line in commit messages. Confidence: 0.90

# Architecture
- Use multi-horizon targets (1/3/5-day direction) jointly for richer LSTM/Transformer supervision. Confidence: 0.65
- For daily price prediction, `vol_adj` (risk-adjusted direction) beats raw direction accuracy by ~7 percentage points. Confidence: 0.60
