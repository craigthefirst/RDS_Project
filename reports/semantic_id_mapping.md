# KKBox Semantic Recovery Report: Language & Genre IDs

KKBox anonymized `language` and `genre_ids` as numeric identifiers. Below are the empirically recovered semantic labels derived from ISRC country prefixes (`song_extra_info.csv`), Unicode title script distributions, and top artist rosters (`songs.csv`).

## 1. Recovered Language Codes

| Code | Semantic Label | OOS Plays | Catalog Songs | Top ISRC Countries | Representative Artists |
|---|---|---|---|---|---|
| `3.0` | **Mandarin** | 110,945 | 106,295 | TW (53,141), HK (11,802), CN (4,358) | 周杰倫 (Jay Chou), 五月天 (Mayday), 田馥甄 (Hebe), Various Artists |
| `52.0` | **English** | 50,317 | 1,336,694 | US (479,179), GB (212,426), DE (133,536) | Various Artists, Ed Sheeran, Maroon 5, The Chainsmokers |
| `31.0` | **Korean** | 20,063 | 39,201 | KR (28,714), GB (2,483), TW (1,594) | Various Artists, BIGBANG, BANGTAN BOYS, TWICE |
| `-1.0` | **Instrumental / Unspecified** | 8,739 | 639,467 | US (169,941), GB (95,450), DE (60,297) | Various Artists, David Guetta, Yiruma, Kevin Kern |
| `17.0` | **Japanese** | 6,694 | 92,518 | JP (79,068), TC (8,253), HK (605) | Hoshino Gen (星野源), RADWIMPS, ONE OK ROCK, ジブリサウンドトラック |
| `10.0` | **Taiwanese Hokkien** | 5,334 | 15,482 | TW (6,285), MT (47), TM (38) | 江蕙 (Jody Jiang), 翁立友, 詹雅雯, 蕭煌奇 (Ricky Hsiao) |
| `24.0` | **Cantonese** | 2,143 | 41,744 | HK (38,316), TW (819), MY (211) | 陳奕迅 (Eason Chan), Beyond, 張學友 (Jacky Cheung), G.E.M.鄧紫棋 |
| `59.0` | **SEA Regional Chinese** | 164 | 8,098 | MY (6,216), ID (1,644), FR (90) | 林淑容, 風格童星组合, 顏秋霞| 曹堅明| 張疊文, 風格童星組合 |
| `45.0` | **Thai** | 55 | 14,435 | TH (14,357), FR (26), JP (13) | รวมศิลปิน, ชิน ชินวุฒ (Chin Chinawut), ทเวนตี้ ไฟร์ เอาเออะ (25 hours), Inspirative |
| `38.0` | **Hindi / Indian** | 1 | 2,385 | IN (1,800), US (227), GB (218) | The Cast of 'We Will Rock You' |

## 2. Recovered Top Genre IDs

| Genre ID | Semantic Label | OOS Plays | Top Languages | Top ISRC Countries | Representative Artists |
|---|---|---|---|---|---|
| `465` | **Pop** | 100,759 | Mandarin (3.0), English (52.0) | TW, US, GB | 五月天 (Mayday), 林俊傑 (JJ Lin), Various Artists, 玖壹壹 |
| `458` | **Mandopop** | 37,642 | Mandarin (3.0), Taiwanese Hokkien (10.0) | TW, HK, CN | 周杰倫 (Jay Chou), 田馥甄 (Hebe), Eric 周興哲, aMEI (張惠妹) |
| `921` | **Soundtrack / OST** | 13,361 | Korean (31.0), Mandarin (3.0) | TW, US, KR | Various Artists, Soyou, 蕭敬騰 (Jam Hsiao), Crush |
| `1609` | **Electronic / Dance** | 10,307 | English (52.0), Instrumental / Unspecified (-1.0) | US, GB, NL | The Chainsmokers, Alan Walker, Calvin Harris, Tiësto |
| `444` | **K-Pop** | 8,366 | Korean (31.0), English (52.0) | KR, US, TW | BIGBANG, BANGTAN BOYS, TWICE, AOA |
| `1259` | **Hip-Hop / Rap** | 7,645 | English (52.0), Mandarin (3.0) | US, TW, KR | 玖壹壹, BIGBANG, 頑童MJ116, Flo Rida |
| `2022` | **Rock** | 5,408 | English (52.0), Japanese (17.0) | US, JP, TW | ONE OK ROCK, RADWIMPS, John Mayer, 棉花糖 (katncandix2) |
| `unknown` | **Unknown / Unassigned** | 3,643 | Mandarin (3.0), English (52.0) | TW, HK, CN | 八三夭 (The Last Day of Summer 831), G.E.M.鄧紫棋, 郭靜 (Claire Kuo), Various Artists |
| `359` | **Alternative / Indie** | 3,561 | English (52.0), Instrumental / Unspecified (-1.0) | US, GB, UK | The xx, Coldplay, Halsey, twenty one pilots |
| `139` | **R&B / Soul** | 2,616 | English (52.0), Korean (31.0) | US, JP, KR | The Weeknd, José James, Usher, Kehlani |
| `2122` | **Jazz / Easy Listening** | 2,366 | English (52.0), Instrumental / Unspecified (-1.0) | US, JP, CN | Lisa Ono (小野リサ), 証聲音樂圖書館 ECHO MUSIC, 詹小櫟, Kenny G |
| `786` | **New Age / Instrumental** | 1,963 | Instrumental / Unspecified (-1.0), Korean (31.0) | TW, US, JP | 宮崎駿映畫名曲集, Yiruma, Dreaming, 噓，龍貓睡著了 |
| `958` | **Classical** | 1,855 | Instrumental / Unspecified (-1.0), English (52.0) | GB, US, DE | Johann Sebastian Bach, Various Artists, 寶寶睡眠音樂, Yo-Yo Ma |
| `437` | **J-Pop** | 1,777 | Japanese (17.0), English (52.0) | JP, TC, US | Hoshino Gen (星野源), Aimer, Lisa Ono (小野リサ), PIKOTARO (ピコ太郎) |
| `451` | **Cantopop** | 1,549 | Mandarin (3.0), Cantonese (24.0) | HK, TW, US | 陳奕迅 (Eason Chan), 張學友 (Jacky Cheung), 王菲 (Faye Wong), Beyond |
| `1616` | **Dance-Pop / Tropical House** | 1,148 | English (52.0), Instrumental / Unspecified (-1.0) | NO, SE, NL | Alan Walker, Martin Garrix| Dua Lipa, Kygo, Martin Garrix| Bebe Rexha |
| `2157` | **Taiwanese Hokkien Pop** | 1,030 | Taiwanese Hokkien (10.0), Mandarin (3.0) | TW, MY | 喬幼, 黃妃, 賴銘偉, 李千娜 (Nana Lee) |
| `1011` | **Country** | 924 | English (52.0), Korean (31.0) | US, GB, QM | Taylor Swift, Lady Antebellum, Blake Shelton, Thomas Rhett |
| `109` | **Urban / Contemporary R&B** | 890 | English (52.0), Japanese (17.0) | US, JP, KR | Usher, MISIA, 吳亦凡 (Kris Wu), Che'Nelle |
| `947` | **Piano / Ambient** | 867 | Instrumental / Unspecified (-1.0), English (52.0) | TW, JP, KR | 噓，龍貓睡著了, 証聲音樂圖書館 ECHO MUSIC, 李欣芸 (CinCin Lee), Dreaming |