# Consolidated Feature Data Types, Corrections & Missing Values

Deduplicated across all **5 original KKBox CSV tables** (`train.csv`, `test.csv`, `songs.csv`, `members.csv`, `song_extra_info.csv`). Strings remain `str` and integer category codes (`city`, `registered_via`) remain integers.

## 1. Consolidated Deduplicated Table (Feature Types & Missing Values)

| Feature | Table(s) | Stored Type | Corrected Type | Missing Values | Sentinel / Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `msno` | `train, test, members` | `str` | `str` | 0 (0.00%) | None |
| `song_id` | `train, test, songs, song_extra_info` | `str` | `str` | 0 (0.00%) | None |
| `source_system_tab` | `train, test` | `str` | `str` | train: 24,849 (0.34%) / test: 8,442 (0.33%) | None |
| `source_screen_name` | `train, test` | `str` | `str` | train: 414,804 (5.62%) / test: 162,883 (6.37%) | None |
| `source_type` | `train, test` | `str` | `str` | train: 21,539 (0.29%) / test: 7,297 (0.29%) | None |
| `target` | `train` | `int64` | **`int8`** | 0 (0.00%) | None |
| `id` | `test` | `int64` | **`int32`** | 0 (0.00%) | None |
| `song_length` | `songs` | `int64` | **`int32`** | 0 (0.00%) | None |
| `genre_ids` | `songs` | `str` | `str` | 94,116 (4.10%) | None |
| `artist_name` | `songs` | `str` | `str` | 0 (0.00%) | None |
| `composer` | `songs` | `str` | `str` | 1,071,358 (46.66%) | None |
| `lyricist` | `songs` | `str` | `str` | 1,945,306 (84.71%) | None |
| `language` | `songs` | `float64` | **`Int16`** | 1 (0.00%) | `-1` Instrumental / Unspecified: 639,467 (27.85%) |
| `city` | `members` | `int64` | **`int16`** | 0 (0.00%) | `city == 1` default/unspecified bucket: 19,445 (56.52%) |
| `bd` | `members` | `int64` | **`int16`** | 0 (0.00%) | `<=0`: 19,934; `>100`: 22 (58.01% invalid/unreported) |
| `gender` | `members` | `str` | `str` | 19,902 (57.85%) | None |
| `registered_via` | `members` | `int64` | **`int16`** | 0 (0.00%) | None |
| `registration_init_time` | `members` | `int64` | **`datetime64[us]`** | 0 (0.00%) | None |
| `expiration_date` | `members` | `int64` | **`datetime64[us]`** | 0 (0.00%) | `19700101` epoch sentinel: 1 |
| `name` | `song_extra_info` | `str` | `str` | 3 (0.00%) | None |
| `isrc` | `song_extra_info` | `str` | `str` | 136,548 (5.95%) | None |

---

## 2. Overleaf LaTeX Table (Copy-Paste Ready)

```latex
% Requires \usepackage{booktabs,graphicx} in Overleaf preamble
\begin{table}[htbp]
\centering
\caption{Consolidated KKBox Original Feature Schema, Data Type Corrections, and Missing Values Across All Five Original CSV Tables (Deduplicated Features).}
\label{tab:kkbox_feature_schema_missingness}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lllll}
\toprule
\textbf{Feature} & \textbf{Table(s)} & \textbf{Stored Type} & \textbf{Corrected Type} & \textbf{Missing Values ($N$, \%)} \\
\midrule
\texttt{msno} & train, test, members & \texttt{str} & \texttt{str} & 0 (0.00\%) \\
\texttt{song\_id} & train, test, songs, song\_extra\_info & \texttt{str} & \texttt{str} & 0 (0.00\%) \\
\texttt{source\_system\_tab} & train, test & \texttt{str} & \texttt{str} & train: 24,849 (0.34\%) / test: 8,442 (0.33\%) \\
\texttt{source\_screen\_name} & train, test & \texttt{str} & \texttt{str} & train: 414,804 (5.62\%) / test: 162,883 (6.37\%) \\
\texttt{source\_type} & train, test & \texttt{str} & \texttt{str} & train: 21,539 (0.29\%) / test: 7,297 (0.29\%) \\
\texttt{target} & train & \texttt{int64} & \texttt{int8} & 0 (0.00\%) \\
\texttt{id} & test & \texttt{int64} & \texttt{int32} & 0 (0.00\%) \\
\texttt{song\_length} & songs & \texttt{int64} & \texttt{int32} & 0 (0.00\%) \\
\texttt{genre\_ids} & songs & \texttt{str} & \texttt{str} & 94,116 (4.10\%) \\
\texttt{artist\_name} & songs & \texttt{str} & \texttt{str} & 0 (0.00\%) \\
\texttt{composer} & songs & \texttt{str} & \texttt{str} & 1,071,358 (46.66\%) \\
\texttt{lyricist} & songs & \texttt{str} & \texttt{str} & 1,945,306 (84.71\%) \\
\texttt{language} & songs & \texttt{float64} & \textbf{\texttt{Int16}} & 1 (0.00\%) \\
\texttt{city} & members & \texttt{int64} & \texttt{int16} & 0 (0.00\%) \\
\texttt{bd} & members & \texttt{int64} & \texttt{int16} & 0 (0.00\%) \\
\texttt{gender} & members & \texttt{str} & \texttt{str} & 19,902 (57.85\%) \\
\texttt{registered\_via} & members & \texttt{int64} & \texttt{int16} & 0 (0.00\%) \\
\texttt{registration\_init\_time} & members & \texttt{int64} & \textbf{\texttt{datetime64[us]}} & 0 (0.00\%) \\
\texttt{expiration\_date} & members & \texttt{int64} & \textbf{\texttt{datetime64[us]}} & 0 (0.00\%) \\
\texttt{name} & song\_extra\_info & \texttt{str} & \texttt{str} & 3 (0.00\%) \\
\texttt{isrc} & song\_extra\_info & \texttt{str} & \texttt{str} & 136,548 (5.95\%) \\
\bottomrule
\end{tabular}%
}
\vspace{4pt}
\parbox{\linewidth}{\footnotesize \textit{Notes:} All 21 unique original features from \texttt{train.csv} (7,377,418 rows), \texttt{test.csv} (2,556,790 rows), \texttt{songs.csv} (2,296,320 rows), \texttt{members.csv} (34,403 rows), and \texttt{song\_extra\_info.csv} (2,295,971 rows). Strings remain \texttt{str} and integer category codes (\texttt{city}, \texttt{registered\_via}) remain integers. Type corrections fix \texttt{songs.language} (stored as \texttt{float64} due to 1 \texttt{NaN} $\rightarrow$ \texttt{Int16}) and \texttt{YYYYMMDD} integer dates (\texttt{registration\_init\_time}, \texttt{expiration\_date} $\rightarrow$ \texttt{datetime64[us]}). Implicit sentinel values: \texttt{members.bd} has 19,956 out-of-range ages ($\le 0$ or $>100$, 58.01\%); \texttt{songs.language} has 639,467 \texttt{-1} codes (27.85\%).}
\end{table}
```
