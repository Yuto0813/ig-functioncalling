# Instagram Function Calling Analyzer (OpenAI gpt-5.2)

Instagram Graph API と OpenAI Function Calling を組み合わせ、自然言語から網羅的なアカウント分析を実行するCLIです。

## 開発要件

### 1. 目的
- 自然言語の分析指示（例: 「直近30日の投稿傾向と改善案を教えて」）から、LLMが必要なAPIを選択して実データ分析を返す。
- Instagram運用担当者が、SQLやBIなしでアカウント健全性・投稿パフォーマンスを即時把握できること。

### 2. 前提権限
本CLIは、以下権限が付与されたアクセストークンを前提とする。
- `__pages_show_list`
- `business_management`
- `instagram_basic`
- `instagram_manage_insights`
- `pages_read_engagement`
- `public_profile`

### 3. 機能要件
- OpenAIモデル: `gpt-5.2`
- Function Calling（Responses API）を用いること。
- 以下ツール関数を実装し、LLMが必要に応じて呼び分けること。
  - `list_managed_pages`
  - `resolve_instagram_account`
  - `get_page_instagram_account`
  - `get_account_overview`
  - `get_account_insights`
  - `list_recent_media`
  - `get_media_insights`
  - `run_comprehensive_analysis`
- 包括分析では最低限以下を返すこと。
  - アカウント概要（フォロワー、投稿数など）
  - アカウントインサイト（reach/impressions/profile_views/follower_count など）
  - 投稿タイプ別件数
  - 投稿頻度（週換算）
  - エンゲージメント指標と上位投稿
  - 具体的改善アクション
- 複数アカウント候補がある場合、候補提示と絞り込みヒントを返すこと。

### 4. 非機能要件
- CLI単体で実行可能であること（サーバ常駐不要）。
- `.env` による機密情報管理。
- APIエラー時も処理継続し、取得不可メトリクスを明示すること。
- デフォルト `max_tool_rounds=8` で過剰ループを防止すること。

### 5. 制約・注意
- Meta APIの仕様変更に備え、`--api-version` で Graph API バージョンを切り替え可能にする。
- メトリクスの可否はアカウント種別・投稿種別で差があるため、一部メトリクスは `metric_errors` に記録される。

## セットアップ（uv）

```bash
uv sync
cp .env.example .env
```

`.env` に以下を設定:

```bash
OPENAI_API_KEY=sk-...
META_ACCESS_TOKEN=EAAB...
OPENAI_MODEL=gpt-5.2
IG_GRAPH_API_VERSION=v22.0
# 任意
IG_PAGE_ID=1234567890
IG_USER_ID=1784....
```

## 実行方法

```bash
uv run python main.py "直近30日の投稿パフォーマンスを分析して、改善案を3つ提示して"
```

オプション例:

```bash
uv run python main.py \
  --default-ig-user-id 1784XXXXXXXX \
  --model gpt-5.2 \
  --stream \
  --max-tool-rounds 10 \
  --verbose \
  "リールと画像投稿の差分を比較して"
```

JSONレスポンスも確認する場合:

```bash
uv run python main.py --dump-json "先月の総括を作って"
```

## 主要CLIオプション
- `--model`: 使用モデル（既定 `gpt-5.2`）
- `--api-version`: Graph APIバージョン（既定 `v22.0`）
- `--default-page-id`: 既定のPage ID
- `--default-ig-user-id`: 既定のIG User ID
- `--max-tool-rounds`: Function Callingの反復上限
- `--verbose`: ツール呼び出しログ表示
- `--stream` / `--no-stream`: テキストのストリーミング表示切替（既定ON）
- `--dump-json`: 最終レスポンスJSON表示

## ブラウザUI（Python）

```bash
uv run streamlit run app.py
```

開いた画面でクエリ入力後に実行できます。  
`Stream output` をONにすると、回答が逐次表示されます。

## トラブルシューティング
- `biography フィールドが存在しない`:
  - `IG_USER_ID` に Page ID を入れている可能性が高いです。`IG_USER_ID` は Instagram Business User ID（多くは `1784...`）を指定してください。
  - 本CLIは `IG_PAGE_ID` が設定されていれば、Page から連携IGアカウントを自動解決します。
- `me/accounts 参照エラー`:
  - User Access Token 以外では失敗することがあります。`IG_PAGE_ID` を設定して Page 経由解決を使ってください。
- `/insights` または `/media` が User ノードで参照できない:
  - 対象IDが Instagram Business User ID ではない可能性があります（Page ID/別IDを指定していないか確認）。
  - Facebookページと Instagram プロアカウント（ビジネス/クリエイター）の連携を確認してください。

## 想定プロンプト例
- `今月のアカウント成長を要因分解して`  
- `過去14日で保存率が高い投稿の共通点を抽出して`  
- `投稿頻度とエンゲージメントの関係を見て、来月の運用案を作って`
