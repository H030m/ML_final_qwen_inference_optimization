# report

書面報告的 PDF 和 LaTeX 原始檔。

- `ML_final_report_group1.pdf`: 書面報告，8 頁。
- `main.tex`: 報告的 LaTeX 原始檔，正文、表格和參考文獻都在這個檔案裡。
- `figures/pd_disaggregation.pdf`: 圖 1，取自簡報第 10 頁。

中文用 xeCJK，要用 XeLaTeX 編譯，跑兩次讓圖表編號和引用更新:

```
xelatex main.tex
xelatex main.tex
```

找不到字型時，把 `main.tex` 開頭的 `\setCJKmainfont{Noto Serif CJK TC}` 換成系統裡有的中文字型。
