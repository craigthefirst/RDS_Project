# Feature Data Types, Type Corrections & Missing Value Audit

Complete verification across all **5 raw KKBox CSV tables** (`train.csv`, `test.csv`, `songs.csv`, `members.csv`, `song_extra_info.csv`) and the **100k merged exploration table** (`data/processed/train_sample_100k.csv`).

---

## 1. Feature Types & Corrections Across All 5 Raw KKBox Tables

| Table | Feature | Raw Pandas Type | Corrected Type | Status | Semantic Role & Fix Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `train.csv` | `msno` | `str` | **`category`** | Corrected (str/object -> category) | Categorical string ID -> category |
| `train.csv` | `song_id` | `str` | **`category`** | Corrected (str/object -> category) | Categorical string ID -> category |
| `train.csv` | `source_system_tab` | `str` | **`category`** | Corrected (str/object -> category) | String categorical -> category |
| `train.csv` | `source_screen_name` | `str` | **`category`** | Corrected (str/object -> category) | String categorical -> category |
| `train.csv` | `source_type` | `str` | **`category`** | Corrected (str/object -> category) | String categorical -> category |
| `train.csv` | `target` | `int64` | **`int8`** | Corrected (int64 -> int8) | Integer binary label -> int8 |
| `test.csv` | `id` | `int64` | **`int32`** | Corrected (int64 -> int32) | Accurate as int64 (downcastable to int32) |
| `test.csv` | `msno` | `str` | **`category`** | Corrected (str/object -> category) | Categorical string ID -> category |
| `test.csv` | `song_id` | `str` | **`category`** | Corrected (str/object -> category) | Categorical string ID -> category |
| `test.csv` | `source_system_tab` | `str` | **`category`** | Corrected (str/object -> category) | String categorical -> category |
| `test.csv` | `source_screen_name` | `str` | **`category`** | Corrected (str/object -> category) | String categorical -> category |
| `test.csv` | `source_type` | `str` | **`category`** | Corrected (str/object -> category) | String categorical -> category |
| `songs.csv` | `song_id` | `str` | **`category`** | Corrected (str/object -> category) | Categorical string ID -> category |
| `songs.csv` | `song_length` | `int64` | **`int32`** | Corrected (int64 -> int32) | Nullable integer after merge (`float64 -> Int32`); int32 in raw `songs.csv` |
| `songs.csv` | `genre_ids` | `str` | **`category`** | Corrected (str/object -> category) | Multi-label categorical string -> category |
| `songs.csv` | `artist_name` | `str` | **`category`** | Corrected (str/object -> category) | Categorical/text identifier -> category |
| `songs.csv` | `composer` | `str` | **`category`** | Corrected (str/object -> category) | Categorical/text identifier -> category |
| `songs.csv` | `lyricist` | `str` | **`category`** | Corrected (str/object -> category) | Categorical/text identifier -> category |
| `songs.csv` | `language` | `float64` | **`Int16`** | Corrected (float64 -> Int16) | Stored as float64 due to 1 NaN -> corrected to nullable `Int16` |
| `members.csv` | `msno` | `str` | **`category`** | Corrected (str/object -> category) | Categorical string ID -> category |
| `members.csv` | `city` | `int64` | **`category`** | Corrected (int64 -> category) | Stored as int64 in raw CSV -> nominal `category` |
| `members.csv` | `bd` | `int64` | **`int16`** | Corrected (int64 -> int16) | Integer with sentinel `<=0` / `>100` anomalies -> `int16` |
| `members.csv` | `gender` | `str` | **`category`** | Corrected (str/object -> category) | String categorical -> category |
| `members.csv` | `registered_via` | `int64` | **`category`** | Corrected (int64 -> category) | Stored as int64 in raw CSV -> nominal `category` |
| `members.csv` | `registration_init_time` | `int64` | **`datetime64[us]`** | Corrected (int64 -> datetime64[us]) | Stored as int64 (`YYYYMMDD`) -> parsed to `datetime64[ns]` |
| `members.csv` | `expiration_date` | `int64` | **`datetime64[us]`** | Corrected (int64 -> datetime64[us]) | Stored as int64 (`YYYYMMDD`) -> parsed to `datetime64[ns]` |
| `song_extra_info.csv` | `song_id` | `str` | **`category`** | Corrected (str/object -> category) | Categorical string ID -> category |
| `song_extra_info.csv` | `name` | `str` | **`category`** | Corrected (str/object -> category) | High-cardinality string -> category |
| `song_extra_info.csv` | `isrc` | `str` | **`category`** | Corrected (str/object -> category) | 12-char ISRC identifier -> category |

---

## 2. Feature Types & Corrections in Merged Exploration Sample (`train_sample_100k.csv`)

After left-joining interactions with `songs.csv` and `song_extra_info.csv`, **13 integer/boolean features** silently upcasted to `float64` or mixed `object` (due to `4`–`8,525` unmatched NaNs) and are corrected below via `apply_corrected_dtypes()`:

| Feature | Raw Merged Type | Corrected Type | Float Held Exact Integers? | Correction Status | Missing Rows (`100k`) |
| :--- | :--- | :--- | :--- | :--- | ---: |
| `msno` | `str` | **`category`** | No | Corrected (str/object -> category) | 0 (0.00%) |
| `song_id` | `str` | **`category`** | No | Corrected (str/object -> category) | 0 (0.00%) |
| `source_system_tab` | `str` | **`category`** | No | Corrected (str/object -> category) | 303 (0.30%) |
| `source_screen_name` | `str` | **`category`** | No | Corrected (str/object -> category) | 4,273 (4.27%) |
| `source_type` | `str` | **`category`** | No | Corrected (str/object -> category) | 195 (0.20%) |
| `target` | `int64` | **`int8`** | No | Corrected (int64 -> int8) | 0 (0.00%) |
| `song_length` | `float64` | **`Int32`** | Yes | Corrected (float64 -> Int32) | 4 (0.00%) |
| `genre_ids` | `str` | **`category`** | No | Corrected (str/object -> category) | 1,502 (1.50%) |
| `artist_name` | `str` | **`category`** | No | Corrected (str/object -> category) | 4 (0.00%) |
| `composer` | `str` | **`category`** | No | Corrected (str/object -> category) | 21,472 (21.47%) |
| `lyricist` | `str` | **`category`** | No | Corrected (str/object -> category) | 40,691 (40.69%) |
| `language` | `float64` | **`Int16`** | Yes | Corrected (float64 -> Int16) | 4 (0.00%) |
| `genre_count` | `float64` | **`Int16`** | Yes | Corrected (float64 -> Int16) | 4 (0.00%) |
| `is_multigenre` | `object` | **`boolean`** | No | Corrected (str/object -> boolean) | 4 (0.00%) |
| `primary_genre` | `str` | **`category`** | No | Corrected (str/object -> category) | 4 (0.00%) |
| `genre_465` | `float64` | **`Int8`** | Yes | Corrected (float64 -> Int8) | 4 (0.00%) |
| `genre_958` | `float64` | **`Int8`** | Yes | Corrected (float64 -> Int8) | 4 (0.00%) |
| `genre_1609` | `float64` | **`Int8`** | Yes | Corrected (float64 -> Int8) | 4 (0.00%) |
| `genre_2022` | `float64` | **`Int8`** | Yes | Corrected (float64 -> Int8) | 4 (0.00%) |
| `genre_2122` | `float64` | **`Int8`** | Yes | Corrected (float64 -> Int8) | 4 (0.00%) |
| `genre_1259` | `float64` | **`Int8`** | Yes | Corrected (float64 -> Int8) | 4 (0.00%) |
| `genre_921` | `float64` | **`Int8`** | Yes | Corrected (float64 -> Int8) | 4 (0.00%) |
| `genre_1152` | `float64` | **`Int8`** | Yes | Corrected (float64 -> Int8) | 4 (0.00%) |
| `genre_786` | `float64` | **`Int8`** | Yes | Corrected (float64 -> Int8) | 4 (0.00%) |
| `genre_139` | `float64` | **`Int8`** | Yes | Corrected (float64 -> Int8) | 4 (0.00%) |
| `isrc_country` | `str` | **`category`** | No | Corrected (str/object -> category) | 8,525 (8.53%) |
| `isrc_year` | `float64` | **`Int16`** | Yes | Corrected (float64 -> Int16) | 8,525 (8.53%) |

---

## 3. Missing Values by Feature Across All 5 Raw KKBox Tables

| Table | Feature | Total Rows | Missing Count | Missing (%) | Populated Count | Unique Values | Implicit / Sentinel Missingness |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `train.csv` | `msno` | 7,377,418 | **0** | 0.00% | 7,377,418 | 30,755 | None |
| `train.csv` | `song_id` | 7,377,418 | **0** | 0.00% | 7,377,418 | 359,966 | None |
| `train.csv` | `source_system_tab` | 7,377,418 | **24,849** | 0.34% | 7,352,569 | 8 | None |
| `train.csv` | `source_screen_name` | 7,377,418 | **414,804** | 5.62% | 6,962,614 | 20 | None |
| `train.csv` | `source_type` | 7,377,418 | **21,539** | 0.29% | 7,355,879 | 12 | None |
| `train.csv` | `target` | 7,377,418 | **0** | 0.00% | 7,377,418 | 2 | None |
| `test.csv` | `id` | 2,556,790 | **0** | 0.00% | 2,556,790 | 2,556,790 | None |
| `test.csv` | `msno` | 2,556,790 | **0** | 0.00% | 2,556,790 | 25,131 | None |
| `test.csv` | `song_id` | 2,556,790 | **0** | 0.00% | 2,556,790 | 224,753 | None |
| `test.csv` | `source_system_tab` | 2,556,790 | **8,442** | 0.33% | 2,548,348 | 8 | None |
| `test.csv` | `source_screen_name` | 2,556,790 | **162,883** | 6.37% | 2,393,907 | 22 | None |
| `test.csv` | `source_type` | 2,556,790 | **7,297** | 0.29% | 2,549,493 | 12 | None |
| `songs.csv` | `song_id` | 2,296,320 | **0** | 0.00% | 2,296,320 | 2,296,320 | None |
| `songs.csv` | `song_length` | 2,296,320 | **0** | 0.00% | 2,296,320 | 146,534 | None |
| `songs.csv` | `genre_ids` | 2,296,320 | **94,116** | 4.10% | 2,202,204 | 1,045 | None |
| `songs.csv` | `artist_name` | 2,296,320 | **0** | 0.00% | 2,296,320 | 222,363 | None |
| `songs.csv` | `composer` | 2,296,320 | **1,071,358** | 46.66% | 1,224,962 | 329,822 | None |
| `songs.csv` | `lyricist` | 2,296,320 | **1,945,306** | 84.71% | 351,014 | 110,924 | None |
| `songs.csv` | `language` | 2,296,320 | **1** | 0.00% | 2,296,319 | 10 | `-1` Instrumental / Unspecified: 639,467 (27.85%) |
| `members.csv` | `msno` | 34,403 | **0** | 0.00% | 34,403 | 34,403 | None |
| `members.csv` | `city` | 34,403 | **0** | 0.00% | 34,403 | 21 | `city == 1` default/unspecified bucket: 19,445 (56.52%) |
| `members.csv` | `bd` | 34,403 | **0** | 0.00% | 34,403 | 95 | `<=0`: 19,934; `>100`: 22 (58.01% invalid/unreported) |
| `members.csv` | `gender` | 34,403 | **19,902** | 57.85% | 14,501 | 2 | None |
| `members.csv` | `registered_via` | 34,403 | **0** | 0.00% | 34,403 | 6 | None |
| `members.csv` | `registration_init_time` | 34,403 | **0** | 0.00% | 34,403 | 3,862 | None |
| `members.csv` | `expiration_date` | 34,403 | **0** | 0.00% | 34,403 | 1,484 | `19700101` epoch sentinel: 1 |
| `song_extra_info.csv` | `song_id` | 2,295,971 | **0** | 0.00% | 2,295,971 | 2,295,971 | None |
| `song_extra_info.csv` | `name` | 2,295,971 | **3** | 0.00% | 2,295,968 | 1,168,978 | None |
| `song_extra_info.csv` | `isrc` | 2,295,971 | **136,548** | 5.95% | 2,159,423 | 1,806,825 | None |

---

## 4. Missing Values by Feature in Merged Exploration Sample (`train_sample_100k.csv`, `100,000` rows)

| Feature | Missing Count | Missing (%) | Corrected Type |
| :--- | ---: | ---: | :--- |
| `lyricist` | **40,691** | 40.69% | `category` |
| `composer` | **21,472** | 21.47% | `category` |
| `isrc_country` | **8,525** | 8.53% | `category` |
| `isrc_year` | **8,525** | 8.53% | `Int16` |
| `source_screen_name` | **4,273** | 4.27% | `category` |
| `genre_ids` | **1,502** | 1.50% | `category` |
| `source_system_tab` | **303** | 0.30% | `category` |
| `source_type` | **195** | 0.20% | `category` |
| `artist_name` | **4** | 0.00% | `category` |
| `genre_1152` | **4** | 0.00% | `Int8` |
| `genre_1259` | **4** | 0.00% | `Int8` |
| `genre_139` | **4** | 0.00% | `Int8` |
| `genre_1609` | **4** | 0.00% | `Int8` |
| `genre_2022` | **4** | 0.00% | `Int8` |
| `genre_2122` | **4** | 0.00% | `Int8` |
| `genre_465` | **4** | 0.00% | `Int8` |
| `genre_786` | **4** | 0.00% | `Int8` |
| `genre_921` | **4** | 0.00% | `Int8` |
| `genre_958` | **4** | 0.00% | `Int8` |
| `genre_count` | **4** | 0.00% | `Int16` |
| `is_multigenre` | **4** | 0.00% | `boolean` |
| `language` | **4** | 0.00% | `Int16` |
| `primary_genre` | **4** | 0.00% | `category` |
| `song_length` | **4** | 0.00% | `Int32` |
| `msno` | **0** | 0.00% | `category` |
| `song_id` | **0** | 0.00% | `category` |
| `target` | **0** | 0.00% | `int8` |
