# <name>_v1

**Question.** <what this run answers>

**Protocol.**
- split: `splits/<file>.txt`
- detector: `<det cache id>` (weights `<file>`, sha256 `<digest>`)
- encoder: `<emb cache id>` (weights `<file>`)
- methods: `<list>`
- configs frozen: yes/no — tag `<git tag>` at `<commit>`

**Command.**
```bash
python -m pt.track --method configs/methods/<m>.yaml --split <split> --det-id <d> --emb-id <e>
python -m pt.evaluate --methods <m...> --split <split> --out experiments/<name>_v1
```

**Result.** <one paragraph + the table in results.csv; mark what is measured vs inferred>
