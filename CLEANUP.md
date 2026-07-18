# 🧹 Project Cleanup - Files to Remove

## Deprecated/Redundant Files

These files are **NOT** part of the clean architecture and can be safely deleted:

### 1. **Redundant Indexing Scripts** (Keep only `reindex_vlm_offline.py`)
- ❌ `reindex_enhanced.py` - Old version
- ❌ `reindex_improved.py` - Old version  
- ❌ `reindex_smart.py` - Old version
- ❌ `build_embeddings.py` - Functionality merged into main indexer
- ❌ `run_index.py` - Use `main.py --mode index` instead

### 2. **Old Config Backup Files**
- ❌ `configs/prompts_old.yaml` - Backup, not used
- ❌ `configs/prompts.yaml.backup` - Backup, not used
- ❌ `configs/prompts_part1.txt` - Fragment, not used

### 3. **Unused Indexer Modules** (If not referenced)
- ⚠️ `indexer/color_extractor.py` - Check if used (likely replaced by VLM)
- ⚠️ `indexer/garment_detector.py` - Check if used (likely replaced by VLM)
- ⚠️ `indexer/image_loader.py` - Check if redundant
- ⚠️ `indexer/smart_extractor.py` - Check if used
- ⚠️ `indexer/metadata_builder.py` - Check if redundant

### 4. **Old Retriever Modules** (If not used)
- ⚠️ `retriever/reranker.py` - Replaced by `improved_reranker.py`?

### 5. **Test Files** (Move to `/tests` or remove)
- 📁 `test_ranking.py` - Should be in `/tests` directory
- 📁 `test_ranking_fast.py` - Should be in `/tests` directory

### 6. **PowerShell Scripts** (Windows-specific, document in README)
- 📝 `setup_online_llm.ps1` - Document usage in README

### 7. **Project Documentation** (Consolidate)
- 📝 `PROJECT_SUMMARY.txt` - Merge into README.md

### 8. **Notebook** (Move to `/notebooks` or `/examples`)
- 📓 `reindex_vlm_colab.ipynb` - Should be in `/notebooks` for examples

### 9. **Cache/Build Artifacts**
- 🗑️ `__pycache__/` directories - Git-ignored but can be cleaned
- 🗑️ `*.pyc` files

---

## Cleanup Commands

### Safe Removal (Definitely redundant)
```bash
# Remove old indexing scripts
rm reindex_enhanced.py
rm reindex_improved.py  
rm reindex_smart.py
rm build_embeddings.py
rm run_index.py

# Remove old config backups
rm configs/prompts_old.yaml
rm configs/prompts.yaml.backup
rm configs/prompts_part1.txt

# Remove project summary (merged to README)
rm PROJECT_SUMMARY.txt

# Clean Python cache
find . -type d -name "__pycache__" -exec rm -rf {} +
find . -type f -name "*.pyc" -delete
```

### Reorganization (Optional)
```bash
# Create directories
mkdir -p notebooks tests

# Move files
mv reindex_vlm_colab.ipynb notebooks/
mv test_ranking.py tests/
mv test_ranking_fast.py tests/
mv setup_online_llm.ps1 scripts/  # Create scripts folder
```

---

## Files to Check Before Removing

Run this command to see if modules are imported anywhere:

```bash
# Check if color_extractor is used
grep -r "from.*color_extractor" .
grep -r "import.*color_extractor" .

# Check if garment_detector is used
grep -r "from.*garment_detector" .
grep -r "import.*garment_detector" .

# Check if smart_extractor is used
grep -r "from.*smart_extractor" .
grep -r "import.*smart_extractor" .

# Check if old reranker is used
grep -r "from.*reranker import" . | grep -v "improved_reranker"
```

If no results, safe to delete!

---

## Final Clean Structure

After cleanup, your project should look like:

```
fashion-retrieval/
├── indexer/
│   ├── __init__.py
│   ├── build_index.py
│   ├── caption_builder.py
│   ├── embedder.py
│   ├── faiss_builder.py
│   └── vlm_parser.py
├── retriever/
│   ├── __init__.py
│   ├── improved_reranker.py
│   ├── metadata_filter.py
│   ├── online_query_parser.py
│   ├── query_parser.py
│   ├── retrieve.py
│   ├── search.py
│   └── text_encoder.py
├── ui/
│   ├── __init__.py
│   ├── app.py
│   └── components.py
├── utils/
│   ├── __init__.py
│   ├── env_loader.py
│   ├── helpers.py
│   └── logger.py
├── configs/
│   ├── config.yaml
│   └── prompts.yaml
├── notebooks/
│   └── reindex_vlm_colab.ipynb
├── tests/
│   ├── test_ranking.py
│   └── test_ranking_fast.py
├── scripts/
│   └── setup_online_llm.ps1
├── .env
├── .gitignore
├── main.py
├── reindex_vlm_offline.py
├── run_ui.py
├── requirements.txt
└── README.md
```

---

## Verification Checklist

After cleanup, verify everything still works:

- [ ] `python main.py --mode index` works
- [ ] `python main.py --mode ui` launches
- [ ] `python main.py --mode search --query "test"` returns results
- [ ] All imports resolve without errors
- [ ] No broken references in code

---

## Git Cleanup (If using Git)

```bash
# Remove from Git history (optional, for large files)
git filter-branch --force --index-filter \
  "git rm --cached --ignore-unmatch reindex_enhanced.py" \
  --prune-empty --tag-name-filter cat -- --all

# Force push (⚠️ WARNING: Rewrites history)
git push origin --force --all
```

**Note:** Only do this if files were committed by mistake. Otherwise, just delete locally and commit.
