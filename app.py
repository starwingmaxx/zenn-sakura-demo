#!/usr/bin/env python3
"""さくらのAI Engine: 複数メモを「1リクエスト」にまとめて日報JSON化するCLI。

さくらのAI Engine の無償プラン（基盤モデル無償プラン）は、トークン量ではなく
「リクエスト回数」で数える（チャット補完: 月3,000回、公式マニュアル記載）。
そこで「メモを1件ずつ投げず、まとめて1リクエストで構造化する」設計を検証する。

使い方:
  export SAKURA_API_KEY="<UUID>:<シークレット>"   # コントロールパネルで発行したアカウントトークン
  python3 app.py digest sample_memos/*.txt          # 複数メモ -> 1リクエストでJSON化
  python3 app.py digest --dry-run sample_memos/*.txt  # リクエスト内容だけ表示（APIは叩かない）
  python3 app.py similar sample_memos/*.txt          # Embeddingsでメモ同士の類似度を出す

依存ライブラリなし（Python標準ライブラリのみ）。
"""

import argparse
import json
import math
import os
import sys
import urllib.error
import urllib.request

BASE_URL = os.environ.get("SAKURA_BASE_URL", "https://api.ai.sakura.ad.jp/v1")
DEFAULT_MODEL = "gpt-oss-120b"              # チャット補完モデル（環境変数 SAKURA_MODEL で変更可）
DEFAULT_EMBED_MODEL = "multilingual-e5-large"  # 埋め込みモデル（環境変数 SAKURA_EMBED_MODEL で変更可）

SYSTEM_PROMPT = """あなたは個人の作業メモを整理するアシスタントです。
入力として複数のメモが「--- メモ i ---」の区切りで与えられます。
各メモについて要約・タグ・抽出タスクを作り、全体のまとめも添えて、
必ず次のJSON形式だけで答えてください。前置きやコードフェンスは付けないでください。

{
  "items": [
    {"index": 1, "summary": "1〜2文の要約", "tags": ["タグ", "..."], "todos": ["やること", "..."]}
  ],
  "overall": "全体を通した1〜2文のまとめ"
}
"""


def get_api_key(dry_run: bool) -> str:
    """環境変数からアカウントトークンを読む。dry-run時はダミーを返す。"""
    key = os.environ.get("SAKURA_API_KEY", "")
    if key:
        return key
    if dry_run:
        return "<YOUR_ACCOUNT_TOKEN>"
    print(
        "エラー: 環境変数 SAKURA_API_KEY が未設定です。\n"
        "さくらのクラウド コントロールパネル → さくらのAI Engine → 左メニュー「アカウントトークン」\n"
        "→「アカウントトークンを作成」で発行した <UUID>:<シークレット> 形式のトークンを設定してください。\n"
        "（トークンは発行時にしか表示されません）",
        file=sys.stderr,
    )
    sys.exit(2)


def post_json(path: str, payload: dict, api_key: str) -> dict:
    """OpenAI互換エンドポイントへPOSTする。"""
    req = urllib.request.Request(
        BASE_URL.rstrip("/") + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        print(f"HTTPエラー {e.code}: {body}", file=sys.stderr)
        if e.code == 429:
            print("※ 429 の場合はレートリミットです。数分おいて再試行してください"
                  "（無償枠内でも発生することが公式マニュアルに記載されています）。", file=sys.stderr)
        sys.exit(1)


def read_texts(paths: list[str]) -> list[str]:
    texts = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            texts.append(f.read().strip())
    return texts


def extract_json(content: str) -> dict:
    """モデル応答からJSONを取り出す（コードフェンスや前置きが混ざっても拾う）。"""
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        start, end = content.find("{"), content.rfind("}")
        if start >= 0 and end > start:
            return json.loads(content[start : end + 1])
        raise


def cmd_digest(args: argparse.Namespace) -> None:
    texts = read_texts(args.files)
    joined = "\n\n".join(f"--- メモ {i + 1} ---\n{t}" for i, t in enumerate(texts))
    payload = {
        "model": os.environ.get("SAKURA_MODEL", DEFAULT_MODEL),
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": joined},
        ],
        "temperature": 0.3,
        # gpt-oss-120b は推論(reasoning)にもトークンを消費し、どちらも max_tokens の
        # 上限に含まれる（公式マニュアルの注意書き）。小さすぎると content が空になる。
        "max_tokens": args.max_tokens,
        "stream": False,
    }
    api_key = get_api_key(args.dry_run)
    if args.dry_run:
        print("== POST", BASE_URL.rstrip("/") + "/chat/completions")
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        print(f"\nメモ {len(texts)} 件を 1 リクエストにまとめています。")
        return

    resp = post_json("/chat/completions", payload, api_key)
    message = resp["choices"][0]["message"]
    content = message.get("content") or ""
    print(f"モデル: {resp.get('model')} / finish_reason: {resp['choices'][0].get('finish_reason')}")
    if resp.get("usage"):
        u = resp["usage"]
        print(f"usage: prompt={u.get('prompt_tokens')} completion={u.get('completion_tokens')} total={u.get('total_tokens')}")
    try:
        result = extract_json(content)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except Exception:
        print("JSONとして解釈できなかったため、生の応答を表示します:")
        print(content)
    print("\nこの実行で消費したチャット補完リクエスト: 1 回（無償枠は月3,000回）")


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def cmd_similar(args: argparse.Namespace) -> None:
    texts = read_texts(args.files)
    payload = {
        "model": os.environ.get("SAKURA_EMBED_MODEL", DEFAULT_EMBED_MODEL),
        "input": texts,
    }
    api_key = get_api_key(args.dry_run)
    if args.dry_run:
        print("== POST", BASE_URL.rstrip("/") + "/embeddings")
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    resp = post_json("/embeddings", payload, api_key)
    vectors = [d["embedding"] for d in sorted(resp["data"], key=lambda d: d["index"])]
    print(f"埋め込み次元数: {len(vectors[0])}")
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            sim = cosine(vectors[i], vectors[j])
            mark = " <= 似ている" if sim >= args.threshold else ""
            print(f"メモ{i + 1} × メモ{j + 1}: {sim:.3f}{mark}")
    print("\nこの実行で消費した embeddings リクエスト: 1 回（無償枠は月10,000回）")


def main() -> None:
    parser = argparse.ArgumentParser(description="さくらのAI Engine バッチ処理CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_digest = sub.add_parser("digest", help="複数メモを1リクエストでJSON化する")
    p_digest.add_argument("files", nargs="+", help="メモのテキストファイル")
    p_digest.add_argument("--max-tokens", type=int, default=4096)
    p_digest.add_argument("--dry-run", action="store_true", help="リクエスト内容だけ表示する")
    p_digest.set_defaults(func=cmd_digest)

    p_sim = sub.add_parser("similar", help="Embeddingsでメモ同士の類似度を出す")
    p_sim.add_argument("files", nargs="+", help="テキストファイル")
    p_sim.add_argument("--threshold", type=float, default=0.80)
    p_sim.add_argument("--dry-run", action="store_true", help="リクエスト内容だけ表示する")
    p_sim.set_defaults(func=cmd_similar)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
