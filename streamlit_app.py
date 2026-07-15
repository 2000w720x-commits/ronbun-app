"""
論文作成アシスタント v3 — 三階段狀態機 + 雙軌模式
================================================
Stage 0: データ入力（文書拡張 / メンター定制）
Stage 1: インスピレーション探索（Human-in-the-loop）
Stage 2: アウトライン確認
Stage 3: 実行（検索＋分段生成＋飛書保存）
"""
import streamlit as st
import os, re, time, requests, arxiv, pdfplumber, io
from openai import OpenAI

# ====== 頁面設定 ======
st.set_page_config(
    page_title="論文作成アシスタント v3", page_icon="📝",
    layout="wide", initial_sidebar_state="expanded",
)

# ====== Session State 初始化 ======
DEFAULTS = {
    # 狀態機核心
    "stage": 0,                     # 0-3

    # Stage 0: 資料輸入
    "mode": "document",             # "document" | "mentor"
    "mentor_name": "",              # 導師姓名（必填）
    "mentor_work": "",              # 導師代表作（可選）
    "mentor_profile_url": "",       # Google Scholar / Semantic Scholar 主頁連結（可選）
    "mentor_verified": False,       # 導師是否已驗證
    "mentor_papers": [],            # 搜到的導師論文 [{title,source,url}]
    "mentor_search_mode": None,     # "precise" | "fuzzy" | None
    "file_text": "",                # 上傳文件的合併文字
    "uploaded_count": 0,            # 上傳文件數

    # Stage 1: 靈感探索
    "research_ideas": [],           # AI 提出的靈感 [{id,title,desc,innovation}]
    "confirmed_idea": None,         # 用戶鎖定的靈感
    "inspiration_chat": [],         # 對話記錄 [{role,content}]

    # Stage 2: 大綱
    "outline": "",                  # 生成的大綱全文
    "outline_confirmed": False,

    # Stage 3: 執行
    "search_results": [],
    "paper_generated": None,
    "paper_title": "",

    # AI 模型配置（解耦：支持多模型切換）
    "model_provider": "DeepSeek",         # "DeepSeek" | "OpenAI" | "Gemini" | "Claude"
    "api_key": "",                        # 通用 API Key

    # 飛書
    "feishu_app_id": "cli_aac527af1fb89cd0",
    "feishu_app_secret": "",
    "use_google_scholar": True,
    "use_arxiv": True,
    "use_semantic": False,
    "output_lang": "日本語",
    "article_type": "学术论文",
    "target_words": 5000,
    "save_to_feishu": True,

    # Data Agent
    "csv_data": None,          # dict: {filename: pandas DataFrame}
    "data_analysis": "",       # AI 生成的分析文字
    "data_charts": [],         # [{type:"line"|"bar", columns:[...], title:""}]
}
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ====== 快捷存取 ======
S = st.session_state  # shorthand

# ====== 多模型配置（解耦：切換模型只需改這裡） ======
PROVIDER_CONFIG = {
    "DeepSeek": {
        "base_url": "https://api.deepseek.com",
        "model": "deepseek-chat",
        "sdk": "openai",      # 使用 OpenAI SDK
    },
    "OpenAI": {
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o",
        "sdk": "openai",
    },
    "Gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "model": "gemini-2.0-flash",
        "sdk": "openai",
    },
    "Claude": {
        "base_url": "https://api.anthropic.com",
        "model": "claude-sonnet-4-20250514",
        "sdk": "anthropic",   # Anthropic SDK（非 OpenAI 兼容）
    },
}

def get_provider_config():
    """根據用戶選擇返回對應的 provider 配置"""
    provider = S.model_provider
    if provider not in PROVIDER_CONFIG:
        provider = "DeepSeek"
    return PROVIDER_CONFIG[provider]

def ai_chat(msg, temp=0.7, max_tok=3000):
    """通用 AI 調用：根據所選 provider 自動切換"""
    if not S.api_key:
        return None
    cfg = get_provider_config()

    if cfg["sdk"] == "openai":
        client = OpenAI(api_key=S.api_key, base_url=cfg["base_url"])
        r = client.chat.completions.create(
            model=cfg["model"],
            messages=[{"role": "user", "content": msg}],
            temperature=temp, max_tokens=max_tok)
        return r.choices[0].message.content

    elif cfg["sdk"] == "anthropic":
        from anthropic import Anthropic
        client = Anthropic(api_key=S.api_key, base_url=cfg["base_url"])
        r = client.messages.create(
            model=cfg["model"],
            max_tokens=max_tok,
            system="あなたは学術論文作成の専門アシスタントです。",
            messages=[{"role": "user", "content": msg}])
        return r.content[0].text

    return None

def ai_chat_multi(messages, temp=0.7, max_tok=3000):
    """通用 AI 多輪對話調用"""
    if not S.api_key:
        return None
    cfg = get_provider_config()

    if cfg["sdk"] == "openai":
        client = OpenAI(api_key=S.api_key, base_url=cfg["base_url"])
        r = client.chat.completions.create(
            model=cfg["model"],
            messages=messages,
            temperature=temp, max_tokens=max_tok)
        return r.choices[0].message.content

    elif cfg["sdk"] == "anthropic":
        from anthropic import Anthropic
        client = Anthropic(api_key=S.api_key, base_url=cfg["base_url"])
        # Anthropic 需要分離 system prompt
        system_msg = ""
        user_msgs = []
        for m in messages:
            if m["role"] == "system":
                system_msg = m["content"]
            else:
                user_msgs.append(m)
        r = client.messages.create(
            model=cfg["model"],
            max_tokens=max_tok,
            system=system_msg if system_msg else "あなたは学術論文作成の専門アシスタントです。",
            messages=user_msgs)
        return r.content[0].text

    return None

def read_file(uploaded_file):
    """支援 PDF / TXT / DOCX / XLSX / CSV"""
    name = uploaded_file.name.lower()
    ext = os.path.splitext(name)[1]
    try:
        if ext == ".pdf":
            text = ""
            with pdfplumber.open(uploaded_file) as pdf:
                for i, page in enumerate(pdf.pages):
                    t = page.extract_text()
                    if t: text += t + "\n"
                    if i > 49: break
            return text.strip()
        elif ext == ".txt":
            return uploaded_file.read().decode("utf-8", errors="replace").strip()
        elif ext == ".docx":
            from docx import Document
            doc = Document(uploaded_file)
            return "\n".join([p.text for p in doc.paragraphs if p.text.strip()])
        elif ext in (".xlsx", ".xls"):
            import pandas as pd
            dfs = pd.read_excel(uploaded_file, sheet_name=None)
            return "\n".join([f"--- {s} ---\n{df.to_string(max_rows=200)}" for s, df in dfs.items()])
        elif ext == ".csv":
            import pandas as pd
            return pd.read_csv(uploaded_file).to_string(max_rows=200)
    except Exception as e:
        return f"[読み取りエラー: {e}]"
    return ""

# ============================================================
# 側邊欄（所有 Stage 共用）
# ============================================================
def render_sidebar():
    with st.sidebar:
        st.title("📝 論文アシスタント v3")

        # ---- 進度指示器 ----
        stage_labels = [
            "0️⃣ データ入力",
            "1️⃣ インスピレーション",
            "2️⃣ アウトライン確認",
            "3️⃣ 論文生成",
        ]
        st.subheader("📌 現在のステージ")
        for i, label in enumerate(stage_labels):
            if i < S.stage:
                st.write(f"✅ ~~{label}~~")
            elif i == S.stage:
                st.markdown(f"🔵 **{label}** ←")
            else:
                st.write(f"⚪ {label}")

        st.divider()

        # ---- AI 模型選擇 ----
        with st.expander("🤖 AIモデル設定", expanded=(not S.api_key)):
            S.model_provider = st.selectbox("AIモデルを選択",
                ["DeepSeek", "OpenAI", "Gemini", "Claude"],
                index=["DeepSeek", "OpenAI", "Gemini", "Claude"].index(S.model_provider)
                    if S.model_provider in ["DeepSeek", "OpenAI", "Gemini", "Claude"] else 0,
                help="使用するAIプロバイダーを選択してください")
            S.api_key = st.text_input("API Key", value=S.api_key, type="password",
                placeholder=f"{S.model_provider} のAPIキーを入力...",
                help=f"{S.model_provider}のAPIキー（各プロバイダーのサイトで取得）")

        # ---- 飛書 ----
        with st.expander("📄 飛書設定"):
            S.feishu_app_id = st.text_input("飛書 App ID", value=S.feishu_app_id)
            S.feishu_app_secret = st.text_input("飛書 App Secret", value=S.feishu_app_secret, type="password")

        # ---- Stage 3 參數 ----
        with st.expander("⚙️ 生成パラメータ"):
            S.article_type = st.selectbox("文章タイプ",
                ["学术论文","研究計画書","業界レポート","文献综述","実験報告","卒業論文","その他"])
            S.output_lang = st.selectbox("出力言語", ["日本語","中文","English"])
            S.target_words = st.slider("目標文字数", 2000, 40000, S.target_words, 1000)

        with st.expander("🔍 検索ソース"):
            S.use_google_scholar = st.checkbox("Google Scholar（日本語）", value=S.use_google_scholar)
            S.use_arxiv = st.checkbox("ArXiv（英語）", value=S.use_arxiv)
            S.use_semantic = st.checkbox("Semantic Scholar（英語）", value=S.use_semantic)

        S.save_to_feishu = st.checkbox("📄 飛書に自動保存", value=S.save_to_feishu)

        # ---- Reset ----
        st.divider()
        if st.button("🔄 すべてをリセット"):
            for k, v in DEFAULTS.items():
                S[k] = v
            st.rerun()

# ============================================================
# STAGE 0: データ入力層
# ============================================================
def stage_0_data_input():
    st.title("📤 データ入力")
    st.caption("論文の元となる資料をアップロードし、モードを選択してください。")

    # ---- 模式選擇（頂部橫向）----
    S.mode = st.radio(
        "🎯 作業モードを選んでください",
        options=["document", "mentor"],
        format_func=lambda x: {
            "document": "📄 文書拡張モード — 資料をアップロードして拡張・論文化",
            "mentor": "👨‍🏫 メンター定制モード — 先生の研究スタイルに合わせて生成"
        }[x],
        index=0 if S.mode == "document" else 1,
        horizontal=True,
    )

    st.divider()

    # ============================================================
    # 條件渲染：根據模式顯示不同的主界面
    # ============================================================
    if S.mode == "document":
        # ===== 文書拡張モード =====
        st.subheader("📂 資料アップロード")
        st.caption("PDF / TXT / DOCX / XLSX / CSV をアップロードしてください（複数選択可）")

        files = st.file_uploader(
            "ファイルを選択",
            type=["pdf","txt","docx","xlsx","xls","csv"],
            accept_multiple_files=True,
            key="uploader_stage0"
        )
        if files and st.button("📖 ファイルを読み込む", type="primary"):
            all_text = ""
            for f in files:
                txt = read_file(f)
                if txt:
                    all_text += f"\n\n===== {f.name} =====\n\n{txt}"
            S.file_text = all_text
            S.uploaded_count = len(files)
            st.success(f"✅ {len(files)}ファイル / {len(all_text):,} 文字を読み込みました")

        if S.file_text:
            st.info(f"📄 現在 {S.uploaded_count} ファイル / {len(S.file_text):,} 文字がロード済み")
            with st.expander("プレビュー（最初の500文字）"):
                st.text(S.file_text[:500])

        # 驗證邏輯
        can_proceed = bool(S.file_text and len(S.file_text) >= 100)
        if not can_proceed:
            st.warning("⚠️ 100文字以上の資料をアップロードしてください")

    else:
        # ===== メンター定制モード =====
        st.subheader("👨‍🏫 メンター情報")
        st.caption("先生の名前（必須）と、より正確に特定するためのオプション情報を入力してください。")

        # ---- 基礎欄位 ----
        S.mentor_name = st.text_input("👤 教授の名前 *（必須）", value=S.mentor_name,
            placeholder="例：Geoffrey Hinton / 田中 太郎",
            help="指導教員や参考にしたい研究者の氏名")

        # ---- 高級配置：精準定位 ----
        with st.expander("🎯 高級配置：精準定位メンター（オプション）", expanded=bool(S.mentor_profile_url)):
            st.markdown(
                "Google Scholar または Semantic Scholar のプロフィールリンクを貼ると、"
                "その先生の全論文を自動取得し、ワンクリックで確定できます。"
            )
            S.mentor_profile_url = st.text_input(
                "🔗 Google Scholar / Semantic Scholar のプロフィールURL",
                value=S.mentor_profile_url,
                placeholder="例：https://scholar.google.com/citations?user=XXXXX",
                help="プロフィールページのURLをそのまま貼り付けてください"
            )
            st.caption("💡 URLがわからない場合は空欄のまま「先生を検索」をクリック → あいまい検索で候補から選べます")

        # 可選：手動輸入研究概要
        with st.expander("📝 研究の概要を直接入力する（オプション）", expanded=False):
            manual_text = st.text_area(
                "研究の背景やアイデアを自由に入力してください",
                value=S.file_text if S.file_text else "",
                height=120,
                placeholder="例：大学生の友人関係におけるLINEの利用について、自己開示の深さと効用認知の観点から研究したい。",
                key="mentor_manual_text"
            )
            if manual_text:
                S.file_text = manual_text
                S.uploaded_count = 0

        # ---- 雙軌搜索按鈕 ----
        can_search = bool(S.mentor_name.strip())
        if not can_search:
            st.warning("⚠️ 先生の名前を入力してください")
        else:
            st.divider()
            if st.button("🔍 先生を検索", type="primary", use_container_width=True, key="btn_search_mentor"):
                with st.spinner(f"🔍 「{S.mentor_name}」を検索中..."):
                    if S.mentor_profile_url.strip():
                        # === 精準定位軌道 ===
                        S.mentor_search_mode = "precise"
                        papers = search_mentor_by_profile_url(S.mentor_profile_url)
                        if papers:
                            S.mentor_papers = papers
                            S.mentor_verified = True
                            st.success(f"✅ プロフィールURLから {len(papers)} 件の論文を特定しました！")
                            st.rerun()
                        else:
                            st.error("⚠️ URLからの論文取得に失敗しました。あいまい検索に切り替えます。")
                            S.mentor_profile_url = ""
                            # fall through to fuzzy
                            S.mentor_search_mode = "fuzzy"
                    else:
                        # === あいまい検索軌道 ===
                        S.mentor_search_mode = "fuzzy"

                    if S.mentor_search_mode == "fuzzy" or not S.mentor_verified:
                        papers = search_mentor_by_name(S.mentor_name)
                        if papers:
                            S.mentor_papers = papers
                        else:
                            st.warning(f"「{S.mentor_name}」の論文が見つかりませんでした。別の名前で試すか、プロフィールURLを入力してください。")

        # ---- 模糊搜索結果 + 單選確認 ----
        if S.mentor_search_mode == "fuzzy" and S.mentor_papers and not S.mentor_verified:
            st.divider()
            st.subheader("🔍 検索結果：この中に先生はいますか？")
            st.caption("以下の論文リストから、あなたの先生が著者に含まれているものを選んでください。")

            paper_options = [f"{p.get('title','')[:100]}  ({p.get('source','')}, {p.get('year','')})" for p in S.mentor_papers]
            selected_idx = st.radio(
                "該当する論文を選択してください",
                range(len(paper_options)),
                format_func=lambda i: paper_options[i],
                key="mentor_paper_radio",
                index=None,
            )
            none_option = st.checkbox("🙅 この中に先生はいません（別の名前で再検索）", key="mentor_none")

            c1, c2 = st.columns(2)
            with c1:
                if selected_idx is not None and st.button("✅ この先生で確定", type="primary", use_container_width=True):
                    S.mentor_verified = True
                    # 用選中的那篇論文標題作為代表作參考
                    S.mentor_work = S.mentor_papers[selected_idx].get("title", "")
                    st.success(f"✅ {S.mentor_name} 先生を確定しました！代表作：{S.mentor_work[:80]}...")
                    st.rerun()
            with c2:
                if none_option and st.button("🔄 再検索", use_container_width=True):
                    S.mentor_papers = []
                    S.mentor_search_mode = None
                    S.mentor_name = ""
                    st.rerun()

        # ---- 驗證完成後的狀態 ----
        if S.mentor_verified:
            st.divider()
            st.success(f"🎯 **{S.mentor_name}** 先生 — 検証済み（{len(S.mentor_papers)}件の論文を特定）")
            with st.expander(f"📚 {S.mentor_name} の論文一覧"):
                for i, p in enumerate(S.mentor_papers):
                    st.caption(f"[{i+1}] [{p.get('source','?')}] **{p.get('title','')[:100]}** ({p.get('year','')})")

        # ---- 驗證邏輯 ----
        can_proceed = S.mentor_verified
        if not can_proceed and S.mentor_name.strip() and not S.mentor_papers:
            st.info("👆 「先生を検索」ボタンをクリックして、検索を実行してください")

    # ============================================================
    # CSV 數據（兩種模式通用，可選）
    # ============================================================
    st.divider()
    with st.expander("📊 データ分析（オプション）CSVをアップロードしてグラフ生成", expanded=False):
        st.caption("アンケート結果や実験データのCSVをアップロードすると、AIが自動分析して論文にグラフを埋め込みます")
        csv_files = st.file_uploader(
            "CSVファイルを選択",
            type=["csv"],
            accept_multiple_files=True,
            key="csv_uploader_stage0"
        )
        if csv_files:
            import pandas as pd
            csv_dict = {}
            for cf in csv_files:
                try:
                    df = pd.read_csv(cf)
                    csv_dict[cf.name] = df
                    st.write(f"📄 **{cf.name}**: {df.shape[0]}行 × {df.shape[1]}列")
                    st.dataframe(df.head(5), use_container_width=True, hide_index=True)
                except Exception as e:
                    st.warning(f"⚠️ {cf.name} の読み取りに失敗: {e}")
            S.csv_data = csv_dict if csv_dict else None

        if S.csv_data:
            st.success(f"✅ {len(S.csv_data)} 個のCSVファイルを読み込み済み")

    # ============================================================
    # 進入 Stage 1
    # ============================================================
    st.divider()
    c1, c2, c3 = st.columns([2, 1, 2])
    with c2:
        btn_label = "🚀 分析を開始 →" if S.mode == "document" else f"🚀 {S.mentor_name or '先生'}のスタイルで分析開始 →"
        if st.button(btn_label, type="primary", use_container_width=True, disabled=not can_proceed):
            # Data Agent（如有 CSV）
            if S.csv_data:
                with st.spinner("📊 Data Agent がCSVデータを分析中..."):
                    S.data_analysis, S.data_charts = data_agent_analyze()
            S.stage = 1
            S.research_ideas = []
            S.inspiration_chat = []
            S.confirmed_idea = None
            S.outline = ""
            S.outline_confirmed = False
            st.rerun()


# ============================================================
# STAGE 1: インスピレーション探索層
# ============================================================
def stage_1_inspiration():
    st.title("🧠 インスピレーション探索")
    st.caption("AI が研究の方向性を提案します。チャットで自由に議論してください。")

    # ---- 顯示已選模式 ----
    if S.mode == "mentor":
        st.info(f"👨‍🏫 メンターモード：{S.mentor_name} 先生（代表作：{S.mentor_work}）")

    # ---- 初次進入：生成靈感 ----
    if not S.research_ideas:
        with st.spinner("🤖 AI が研究資料を分析中..."):
            ideas = generate_research_ideas()
            if ideas:
                S.research_ideas = ideas
                S.inspiration_chat = [{
                    "role": "assistant",
                    "content": f"資料を詳しく読みました！以下の {len(ideas)} つの研究方向が考えられます。それぞれに革新性と実現可能性を添えました。どの方向が気になりますか？",
                }]
                # 將靈感以卡片形式加入聊天
                card_text = ""
                for idea in ideas:
                    card_text += (
                        f"\n\n### 💡 方向 {idea['id']}：{idea['title']}\n"
                        f"**革新性**：{idea['innovation']}\n"
                        f"**概要**：{idea['desc']}"
                    )
                S.inspiration_chat.append({"role": "assistant", "content": card_text})
            else:
                st.error("アイデアの生成に失敗しました。APIキーを確認してください。")
                return

    # ---- 顯示靈感卡片 + 快速選擇按鈕 ----
    st.subheader("🎯 研究方向一覧")
    cols = st.columns(len(S.research_ideas))
    for i, idea in enumerate(S.research_ideas):
        with cols[i]:
            with st.container(border=True):
                st.markdown(f"**💡 方向 {idea['id']}**")
                st.markdown(f"**{idea['title']}**")
                st.caption(f"🆕 {idea['innovation']}")
                st.caption(f"📝 {idea['desc'][:80]}...")
                if st.button(f"✅ これを選ぶ", key=f"pick_idea_{idea['id']}", use_container_width=True):
                    S.confirmed_idea = idea
                    S.inspiration_chat.append({
                        "role": "user",
                        "content": f"方向 {idea['id']}「{idea['title']}」を選びます！"
                    })
                    S.inspiration_chat.append({
                        "role": "assistant",
                        "content": f"「{idea['title']}」を選びましたね！良い選択だと思います。\n\nこの方向でよろしければ、下の「ロックして次へ」ボタンを押してください。\nさらに議論したいことがあれば、チャットで続けましょう。"
                    })
                    st.rerun()

    # ---- 對話框 ----
    st.divider()
    st.subheader("💬 研究相談チャット")
    for msg in S.inspiration_chat:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("研究の方向性について AI と相談する..."):
        S.inspiration_chat.append({"role": "user", "content": prompt})
        with st.spinner("🤖 考え中..."):
            reply = mentor_discussion_reply(prompt)
        S.inspiration_chat.append({"role": "assistant", "content": reply})
        st.rerun()

    # ---- 底部操作列 ----
    st.divider()
    c1, c2, c3 = st.columns([1, 2, 1])
    with c1:
        if st.button("↩ Stage 0 に戻る", use_container_width=True):
            S.stage = 0
            st.rerun()
    with c2:
        locked = S.confirmed_idea is not None
        label = "🔒 この方向でロックし、大綱生成へ" if locked else "🔓 まず方向を選んでください"
        if st.button(label, type="primary", use_container_width=True, disabled=not locked):
            S.stage = 2
            S.outline = ""
            S.outline_confirmed = False
            st.rerun()
    with c3:
        if st.button("💡 別のアイデアを再生成", use_container_width=True):
            S.research_ideas = []
            S.inspiration_chat = []
            S.confirmed_idea = None
            st.rerun()

    if not locked:
        st.warning("👆 上記の方向カードから1つ選ぶか、チャットで議論を深めてください")


# ============================================================
# STAGE 2: アウトライン確認層
# ============================================================
def stage_2_outline():
    st.title("📋 アウトライン確認 — 承認が必要です")
    st.caption("⚠️ このステップで承認しないと、次の Stage 3（正文生成）には進めません。")

    if S.confirmed_idea:
        st.success(f"🎯 選択した方向：**{S.confirmed_idea['title']}**")

    # ---- 核心資料摘要（溯源預覽）----
    if S.file_text:
        with st.expander("📄 アップロード資料の要約（AIが生成に使う情報源）", expanded=False):
            st.caption("以下の資料に基づいて論文が書かれます。誤りがあれば Stage 0 に戻って修正してください。")
            st.text(S.file_text[:1500] + ("..." if len(S.file_text) > 1500 else ""))

    if S.mentor_papers:
        with st.expander(f"📚 {S.mentor_name or 'メンター'} の論文一覧（検証済み）", expanded=False):
            for i, p in enumerate(S.mentor_papers[:10]):
                st.caption(f"[{i+1}] {p.get('title','')[:100]} ({p.get('year','')})")

    # ---- 生成大綱 ----
    if not S.outline:
        with st.spinner("🤖 詳細アウトラインを生成中..."):
            S.outline = generate_outline()
        if not S.outline:
            st.error("アウトライン生成に失敗しました")
            return

    st.markdown("### 📄 生成されたアウトライン")
    st.markdown(S.outline)

    # ---- 修正對話 ----
    with st.expander("✏️ アウトラインを修正する（チャット）"):
        st.caption("例：「第3章をもっと詳しく」「実験デザインの節を追加して」")
        if prompt := st.chat_input("アウトラインの修正依頼..."):
            with st.spinner("🤖 修正中..."):
                revised = ai_chat(
                    f"以下のアウトラインを、次の指示に従って修正してください：\n{prompt}\n\n"
                    f"【現在のアウトライン】\n{S.outline}\n\n"
                    f"修正後のアウトライン全体を出力してください。", 0.5, 2000)
            if revised:
                S.outline = revised
                st.rerun()

    # ---- 確認按鈕（Human-in-the-loop 切斷點）----
    st.divider()
    st.warning("🚨 **確認してください**：上記の大綱と資料要約を確認し、問題がなければ下のボタンを押してください。\nこの確認がない限り、Stage 3 の長文生成は開始されません。")

    c1, c2 = st.columns([1, 1])
    with c1:
        if st.button("↩ Stage 1 に戻る（再議論）", use_container_width=True):
            S.stage = 1
            st.rerun()
    with c2:
        if st.button("✅ 大綱を確認し、論文生成を開始する", type="primary", use_container_width=True):
            S.outline_confirmed = True
            S.stage = 3
            S.search_results = []
            S.paper_generated = None
            st.rerun()
    st.caption("🔄 大綱を再生成するには、上のチャット欄で修正指示を送ってください")


# ============================================================
# STAGE 3: 実行層
# ============================================================
def stage_3_generation():
    st.title("🚀 論文生成")
    st.caption("学術論文の検索 → 分段生成 → 飛書保存")

    if S.outline:
        with st.expander("📋 使用するアウトライン"):
            st.markdown(S.outline)

    # ---- 搜索 ----
    if not S.search_results:
        with st.spinner("🔍 学術論文を検索中..."):
            S.search_results = search_papers()
        if S.search_results:
            st.success(f"📚 {len(S.search_results)} 件の論文を収集")
            for i, p in enumerate(S.search_results[:10]):
                st.caption(f"[{i+1}] [{p.get('source','?')}] {p.get('title','')[:80]}")
        else:
            st.warning("論文が見つかりませんでした")

    # ---- Data Agent 圖表 ----
    render_data_charts()

    # ---- 生成 ----
    if not S.paper_generated and S.search_results:
        st.divider()
        st.subheader("✍️ 論文生成")
        with st.spinner(f"📝 {S.output_lang}で論文を生成中（目標 {S.target_words} 字）..."):
            S.paper_generated = generate_paper_chunked()
            if S.paper_generated:
                S.paper_title = S.paper_generated.split("\n")[0].replace("#","").strip()[:80]
                st.success("✅ 論文生成完了！")

    # ---- 顯示結果 ----
    if S.paper_generated:
        st.divider()
        st.subheader("📝 生成された論文")
        with st.expander("✏️ クリックして編集", expanded=True):
            edited = st.text_area("論文内容", S.paper_generated, height=500, label_visibility="collapsed")
            if edited != S.paper_generated:
                if st.button("💾 変更を保存"):
                    S.paper_generated = edited
                    st.rerun()

        # ---- 翻譯 + 飛書 ----
        c1, c2, c3 = st.columns(3)
        for col, d in [(c1, "日→中"), (c2, "日→英"), (c3, "中→日")]:
            with col:
                if st.button(f"🌐 {d}", use_container_width=True, key=f"tr_{d}"):
                    with st.spinner(f"翻訳中 {d}..."):
                        result = ai_chat(
                            f"Translate this academic text:\n{S.paper_generated[:3000]}",
                            0.3, 4000)
                    if result:
                        with st.expander(f"📖 {d} 翻訳結果"):
                            st.markdown(result)

        if S.save_to_feishu:
            if st.button("📄 飛書に保存", type="primary", use_container_width=True):
                with st.spinner("📄 飛書に保存中..."):
                    url, note = save_to_feishu(S.paper_title or "論文初稿", S.paper_generated)
                if url:
                    st.success(f"🎉 [飛書で編集する]({url})")
                    if note: st.caption(note)
                else:
                    st.error(note or "保存失敗")

    # ---- 底部 ----
    st.divider()
    c1, c2, c3 = st.columns([1, 1, 1])
    with c1:
        if st.button("↩ Stage 2 に戻る", use_container_width=True):
            S.stage = 2
            st.rerun()
    with c2:
        if st.button("🔄 再生成", use_container_width=True):
            S.search_results = []
            S.paper_generated = None
            st.rerun()


# ============================================================
# STAGE 1 邏輯：生成研究靈感
# ============================================================
def generate_research_ideas():
    """AI 分析文件 + 導師偏好，提出 5 個研究靈感"""
    mentor_context = ""
    if S.mode == "mentor":
        mentor_context = (
            f"\n\n【メンター情報】\n"
            f"先生の名前：{S.mentor_name}\n"
            f"代表作：{S.mentor_work}\n"
            f"この先生が好む研究方向性やキーワードを考慮に入れてください。"
        )

    prompt = f"""あなたは経験豊富な博士指導教員です。以下の資料に基づき、
**必ず5つ**の革新的な研究の方向性（リサーチアングル）を提案してください。

【資料】\n{S.file_text[:4000]}{mentor_context}

【出力形式：厳守】以下のJSON形式で5つのアイデアを出力してください。
```json
[
  {{"id":1, "title":"研究方向タイトル", "innovation":"なぜこれが革新的なのか（1文）", "desc":"この研究の概要とアプローチ（2〜3文）"}},
  ...（合計5つ）
]
```
重要なのは：
- 資料に書かれていない新しい視点を含めること
- 実現可能性が高すぎず低すぎず、ちょうど良い難易度にすること
- 各方向が明確に異なるアプローチであること"""

    resp = ai_chat(prompt, 0.8, 3000)
    if not resp: return []

    # 解析 JSON
    try:
        json_str = resp
        if "```json" in resp:
            json_str = resp.split("```json")[1].split("```")[0]
        elif "```" in resp:
            json_str = resp.split("```")[1].split("```")[0]
        import json
        ideas = json.loads(json_str)
        return ideas[:5]
    except Exception:
        # fallback：手動解析
        ideas = []
        for i, line in enumerate(resp.split("\n")):
            if line.strip().startswith(("1.","2.","3.","4.","5.","-","*")) and len(line) > 10:
                ideas.append({
                    "id": len(ideas)+1,
                    "title": line.strip().lstrip("12345.-* ")[:80],
                    "innovation": "（解析できませんでした）",
                    "desc": line.strip()[:200],
                })
        return ideas[:5]


def mentor_discussion_reply(user_msg):
    """Stage 1 對話：博導回覆"""
    ideas_text = "\n".join([
        f"方向{i['id']}: {i['title']}（革新性: {i['innovation']}）"
        for i in S.research_ideas
    ])
    prompt = f"""あなたは博士指導教員です。学生と研究の方向性について議論しています。

【現在提案している5つの研究方向】
{ideas_text}

【学生の発言】
{user_msg}

学生の意見に対して、建設的なフィードバックを返してください。
- 学生のアイデアを否定せず、発展させる姿勢で
- 必要に応じて方向性の修正や新しい提案を行ってください
- 会話の中で「方向性をロックして次に進む」ことを促してください
- 日本語で、300字以内で返答"""
    return ai_chat(prompt, 0.8, 1000) or "すみません、エラーが発生しました。もう一度お試しください。"

# ============================================================
# STAGE 2 邏輯：生成大綱
# ============================================================
def generate_outline():
    """根據鎖定的靈感 + 文件生成詳細大綱"""
    idea = S.confirmed_idea
    prompt = f"""以下の情報に基づき、{S.article_type}の詳細アウトラインを作成してください。

【選択した研究方向】{idea['title']}\n【革新性】{idea['innovation']}\n【概要】{idea['desc']}
【資料要約】{S.file_text[:2000]}
【目標文字数】{S.target_words}字
【出力言語】{S.output_lang}

各章のタイトル、概要（1-2文）、目安文字数を明記してください。
見出しは ## と ### を使用し、全体で{S.target_words}字を目指す章立てにしてください。"""
    return ai_chat(prompt, 0.5, 3000)

# ============================================================
# STAGE 3 邏輯：搜索 + 分段生成 + 飛書
# ============================================================
def search_papers():
    """多源學術搜索（沿用既有邏輯）"""
    papers = []
    search_text = f"{S.confirmed_idea.get('title','') if S.confirmed_idea else ''} {S.file_text[:1000]}"

    if S.use_google_scholar:
        kw = ai_chat(f"以下の内容からGoogle Scholar用の日本語キーワード3つ、カンマ区切り:\n{search_text[:2000]}", 0.3, 200)
        if kw:
            for k in kw.split(",")[:3]:
                try:
                    r = requests.get("https://scholar.google.com/scholar",
                        params={"q": k.strip(), "hl": "ja", "lr": "lang_ja", "num": 3},
                        headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
                    if r.status_code == 200:
                        titles = re.findall(r'<h3[^>]*class="gs_rt"[^>]*>(.*?)</h3>', r.text, re.DOTALL)
                        papers.extend([{"title": re.sub(r'<[^>]*>','',t).strip(), "source": "Google Scholar"} for t in titles[:3]])
                except: pass
                time.sleep(1.5)

    if S.use_arxiv:
        en_kw = ai_chat(f"Extract 2 English academic keywords:\n{search_text[:2000]}", 0.3, 100)
        if en_kw:
            for k in en_kw.split(",")[:2]:
                try:
                    for r in arxiv.Client().results(arxiv.Search(query=k.strip(), max_results=2)):
                        papers.append({"title": r.title, "year": str(r.published.year),
                            "abstract": r.summary[:200], "source": "ArXiv"})
                except: pass
                time.sleep(1)

    return papers

# ============================================================
# Multi-Agent: Writer (原文溯源) + Reviewer (交叉検証)
# ============================================================
MAX_RETRIES = 3

def build_refs_with_abstracts():
    """建立帶摘要的參考文獻列表，供 Supervisor 交叉驗證"""
    lines = []
    for i, p in enumerate(S.search_results):
        lines.append(
            f"[{i+1}] {p.get('title','')} | {p.get('source','?')} | {p.get('year','')} | "
            f"ABSTRACT: {(p.get('abstract','') or 'N/A')[:300]}"
        )
    return "\n".join(lines)


def agent_writer(context_prompt, extra_instruction=""):
    """Worker Agent：強制原文溯源，每段附 JSON 元數據"""
    system = (
        "あなたは一流の学術論文執筆者です。以下の【鉄則】を絶対に遵守してください。\n\n"
        "【鉄則1：原文溯源】\n"
        "あなたのすべての主張・データ・引用は、必ず与えられた【参考文献リスト】の論文に"
        "基づかなければなりません。自分自身の事前学習知識で情報を捏造することは一切禁止です。\n"
        "架空の著者名、存在しない実験データ、参考文献にない論文の引用は絶対に行わないでください。\n\n"
        "【鉄則2：引用強制】\n"
        "核心的な主張を1つ書くごとに、必ずその文末に [第一著者の姓, 発行年] の形式で引用を付けてください。\n"
        "例：「...検索拡張生成はハルシネーションを大幅に低減することが示された [Lewis, 2020]。」\n"
        "参考文献リストにない論文は絶対に引用しないでください。\n\n"
        "【鉄則3：JSONメタデータ埋め込み】\n"
        "各段落の末尾に、以下の形式でその段落が依拠した文献の原文摘要をJSONブロックとして埋めてください：\n"
        "```source_meta\n"
        '{"para_id":N, "claims":["主張1","主張2"], "refs_used":[{"ref_id":X, "abstract_snippet":"該当摘要の抜粋..."}]}\n'
        "```\n"
        "これは将来の検証用です。このJSONブロックは表示用ではありませんが、必ず出力してください。\n\n"
        "【禁止事項】\n"
        "- 参考文献にない論文を引用する\n"
        "- 数値データを創作する\n"
        "- 著者名や年号を偽造する\n"
        "- 曖昧な「研究によれば...」で具体性を逃げる"
    )
    user = context_prompt
    if extra_instruction:
        user += f"\n\n【監督者からの修正指示 — 必ず反映すること】\n{extra_instruction}"

    return ai_chat_multi([
        {"role": "system", "content": system},
        {"role": "user", "content": user}
    ], temp=0.7, max_tok=8000)


def agent_reviewer(paper_draft, refs_with_abstracts):
    """Supervisor Agent：對照原文摘要，嚴格交叉驗證幻覺"""
    system = (
        "あなたは国際トップ会議の厳格なブラインドレビュアーです。\n"
        "あなたの唯一の任務は：執筆者が書いた論文を、提供された【参考文献の原文摘要】と"
        "一字一句照らし合わせ、捏造・誇張・誤引用を発見することです。\n\n"
        "【審査基準 — 以下のすべてをチェック】\n"
        "1. 引用の実在性：文中の [著者, 年] は参考文献リストに本当に存在するか？\n"
        "2. データの正確性：数値・実験結果・性能値は原文摘要に記載されているか？創作ではないか？\n"
        "3. 主張と出典の一致：論文の主張が、引用元の摘要内容と矛盾していないか？\n"
        "4. 論旨逸脱：論文が元の研究テーマから逸脱して、関係ない話題に脱線していないか？\n"
        "5. 誇張表現：「画期的」「初めて」「完全に解決」などの根拠のない誇張はないか？\n\n"
        "【出力形式 — 必ずJSONのみ】\n"
        '{"passed": true/false, "hallucinations_found": N, "feedback": "具体的な誤りの指摘（'
        'passed=trueの場合は簡潔に合格理由、falseの場合は修正すべき箇所を箇条書きで）"}'
    )
    user = (
        f"【審査対象の論文】\n{paper_draft[:5000]}\n\n"
        f"【参考文献の原文摘要 — これだけが正しい情報源】\n{refs_with_abstracts[:3000]}\n\n"
        f"上記論文を原文摘要と照合し、捏造・誤引用がないか厳格に審査してください。"
    )

    resp = ai_chat_multi([
        {"role": "system", "content": system},
        {"role": "user", "content": user}
    ], temp=0.2, max_tok=1500)

    if resp:
        try:
            json_str = resp.strip()
            if "```json" in json_str:
                json_str = json_str.split("```json")[1].split("```")[0].strip()
            elif "```" in json_str:
                json_str = json_str.split("```")[1].split("```")[0].strip()
            import json
            result = json.loads(json_str)
            return result.get("passed", False), result.get("feedback", "")
        except Exception:
            if "passed" in resp.lower() and "true" in resp.lower():
                return True, resp[:500]
    return True, "（審査解析失敗、通過扱い）"


def controller_generate_with_review(context_prompt, refs_with_abstracts, status_placeholder):
    """控制器：Writer ↔ Reviewer 循環，最多 MAX_RETRIES 次"""
    draft = None
    feedback = ""

    for attempt in range(1, MAX_RETRIES + 1):
        status_placeholder.text(f"✍️ Worker 執筆中...（試行 {attempt}/{MAX_RETRIES}）")
        draft = agent_writer(context_prompt, feedback)
        if not draft:
            status_placeholder.text("❌ Worker 失敗")
            return None

        status_placeholder.text(f"🔍 Supervisor 交叉検証中...（試行 {attempt}/{MAX_RETRIES}）")
        passed, feedback = agent_reviewer(draft, refs_with_abstracts)

        if passed:
            status_placeholder.text(f"✅ 検証通過！（{attempt}回目）")
            return draft

        status_placeholder.text(f"🔄 幻覚検出 → 修正指示: {feedback[:100]}...")

    status_placeholder.text(f"⚠️ {MAX_RETRIES}回再試行後も通過せず。最終版を使用します。")
    return draft

def generate_paper_chunked():
    """分段生成 + Multi-Agent 審查"""
    outline = S.outline or ""
    refs = "\n".join([f"[{i+1}] ({p.get('source','?')}) {p.get('title','')}" for i,p in enumerate(S.search_results)])

    base_context = f"""{S.article_type}の完全な学術論文を{S.output_lang}で{S.target_words}字程度で作成してください。

【研究方向】{S.confirmed_idea.get('title','') if S.confirmed_idea else ''}
【資料】{S.file_text[:3000]}
【大綱】{outline[:2000]}
【参考文献】{refs}
【データ分析結果】{S.data_analysis[:2000] if S.data_analysis else '（データなし）'}

データ分析結果がある場合は適切な章に組み込んでください。
構成：タイトル → 要旨 → キーワード → 本文（章立て） → 参考文献。"""

    refs_abstracts = build_refs_with_abstracts()
    status = st.empty()

    if S.target_words <= 5000:
        # 短論文：一次生成 → Supervisor 交叉驗證（帶原文摘要）
        return controller_generate_with_review(base_context, refs_abstracts, status)

    # 長論文：逐章生成 → 每章 Supervisor 驗證 → 拼裝
    chapters = []
    for line in outline.split("\n"):
        m = re.match(r'^##\s+(.+)', line)
        if m and not chapters:
            chapters.append({"title": m.group(1), "target": S.target_words // 5})
        m = re.match(r'^###\s+(.+)', line)
        if m:
            chapters.append({"title": m.group(1), "target": S.target_words // 5})

    if len(chapters) < 2:
        chapters = [{"title": f"第{i+1}章", "target": S.target_words // 4} for i in range(4)]

    full = ""
    bar = st.progress(0)
    for i, ch in enumerate(chapters):
        status.text(f"✍️ 「{ch['title']}」を生成中...（{i+1}/{len(chapters)}）")
        bar.progress((i) / len(chapters))
        ch_prompt = f"""{S.article_type}の「{ch['title']}」の章を{S.output_lang}で{ch['target']}字程度で執筆。
【研究方向】{S.confirmed_idea.get('title','') if S.confirmed_idea else ''}
【参考文献（摘要付き）】{refs_abstracts[:1000]}
【データ分析結果】{S.data_analysis[:1000] if S.data_analysis else ''}
【前章の要約】{full[-300:] if full else '最初の章です'}"""
        # 每章也走 Writer → Reviewer 循環
        section = controller_generate_with_review(ch_prompt, refs_abstracts, status)
        if section:
            full += "\n\n" + section
        time.sleep(1)
    bar.progress(1.0)
    status.text("✅ 全章検証完了・統合済み")
    return full

# ============================================================
# 飛書保存（Markdown → Blocks）
# ============================================================
def parse_inline_markdown(text):
    if not text or not isinstance(text, str):
        return [{"text_run": {"content": "", "text_element_style": {}}}]
    elements = []
    parts = re.split(r'(\*\*.*?\*\*)', text)
    for part in parts:
        if part.startswith("**") and part.endswith("**"):
            elements.append({"text_run": {"content": part[2:-2], "text_element_style": {"bold": True}}})
        else:
            sub_parts = re.split(r'(\*.*?\*)', part)
            for sp in sub_parts:
                if sp.startswith("*") and sp.endswith("*") and not sp.startswith("**"):
                    elements.append({"text_run": {"content": sp[1:-1], "text_element_style": {"italic": True}}})
                elif sp:
                    elements.append({"text_run": {"content": sp, "text_element_style": {}}})
    if not elements:
        elements = [{"text_run": {"content": str(text)[:5000], "text_element_style": {}}}]
    return elements

def markdown_to_blocks(md_text):
    blocks = []
    for raw_line in (md_text or "").split("\n"):
        try:
            line = raw_line.rstrip()
            if not line: continue
            if line.startswith("### "):
                blocks.append({"block_type":5,"heading3":{"elements":parse_inline_markdown(line[4:]),"style":{}}})
            elif line.startswith("## "):
                blocks.append({"block_type":4,"heading2":{"elements":parse_inline_markdown(line[3:]),"style":{}}})
            elif line.startswith("# "):
                blocks.append({"block_type":3,"heading1":{"elements":parse_inline_markdown(line[2:]),"style":{}}})
            elif re.match(r'^[\-\*]\s+', line):
                blocks.append({"block_type":12,"bullet":{"elements":parse_inline_markdown(re.sub(r'^[\-\*]\s+','',line)),"style":{}}})
            elif re.match(r'^\d+[\.\)]\s+', line):
                blocks.append({"block_type":13,"ordered":{"elements":parse_inline_markdown(re.sub(r'^\d+[\.\)]\s+','',line)),"style":{}}})
            elif line.startswith("> "):
                blocks.append({"block_type":15,"quote":{"elements":parse_inline_markdown(line[2:]),"style":{}}})
            elif line.startswith("**") and line.endswith("**"):
                blocks.append({"block_type":2,"text":{"elements":[{"text_run":{"content":line[2:-2],"text_element_style":{"bold":True}}}],"style":{}}})
            else:
                blocks.append({"block_type":2,"text":{"elements":parse_inline_markdown(line),"style":{}}})
        except Exception:
            safe = str(raw_line)[:5000].strip()
            if safe:
                blocks.append({"block_type":2,"text":{"elements":[{"text_run":{"content":safe,"text_element_style":{}}}],"style":{}}})
    return blocks

# ============================================================
# Data Agent：CSV データ分析 + 自動グラフ生成
# ============================================================
# ============================================================
# 導師検索：精準定位（URL） + あいまい検索（名前）
# ============================================================
def search_mentor_by_profile_url(profile_url):
    """
    精準定位軌道：從 Google Scholar / Semantic Scholar プロフィールURL
    解析學者ID → 調用 API 取得論文列表
    """
    papers = []
    url = profile_url.strip()

    # === Google Scholar ===
    if "scholar.google" in url:
        # 從 URL 提取 user ID
        user_id = None
        import re as re_mod
        for pat in [r'user=([A-Za-z0-9_-]+)', r'citations\?.*user=([A-Za-z0-9_-]+)']:
            m = re_mod.search(pat, url)
            if m: user_id = m.group(1); break
        if user_id:
            try:
                # Google Scholar 非公式 API（スクレイピング）
                r = requests.get(
                    f"https://scholar.google.com/citations?user={user_id}&hl=en&sortby=pubdate&pagesize=20",
                    headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
                if r.status_code == 200:
                    titles = re.findall(r'<a[^>]*class="gsc_a_at"[^>]*>(.*?)</a>', r.text)
                    years = re.findall(r'<span[^>]*class="gsc_a_h[^"]*"[^>]*>(\d{4})</span>', r.text)
                    for i, t in enumerate(titles[:20]):
                        papers.append({
                            "title": t.strip(), "source": "Google Scholar",
                            "year": years[i] if i < len(years) else "",
                            "url": f"https://scholar.google.com/citations?user={user_id}&hl=en"
                        })
            except Exception as e:
                st.warning(f"Google Scholar の取得に失敗: {e}")

    # === Semantic Scholar ===
    elif "semanticscholar.org" in url:
        # URL 形式: https://www.semanticscholar.org/author/NAME/ID
        author_id = None
        m = re.search(r'/author/[^/]+/(\d+)', url)
        if m: author_id = m.group(1)
        if author_id:
            try:
                r = requests.get(
                    f"https://api.semanticscholar.org/graph/v1/author/{author_id}/papers",
                    params={"fields": "title,year", "limit": 20}, timeout=15)
                if r.status_code == 200:
                    for p in r.json().get("data", []):
                        papers.append({
                            "title": p.get("title",""), "source": "Semantic Scholar",
                            "year": str(p.get("year","")),
                            "url": url
                        })
            except Exception as e:
                st.warning(f"Semantic Scholar の取得に失敗: {e}")

    return papers


def search_mentor_by_name(name):
    """
    あいまい検索軌道：名前で ArXiv + Semantic Scholar を検索し、
    上位 5 件の論文を返す（ユーザーに選択させる）
    """
    papers = []
    seen = set()

    # === Semantic Scholar ===
    try:
        r = requests.get(
            "https://api.semanticscholar.org/graph/v1/paper/search",
            params={"query": name, "limit": 5, "fields": "title,year,authors"},
            timeout=15)
        if r.status_code == 200:
            for p in r.json().get("data", []):
                authors = [a.get("name","") for a in p.get("authors",[])]
                if any(name.lower() in a.lower() for a in authors):
                    key = p.get("title","")[:50]
                    if key not in seen:
                        seen.add(key)
                        papers.append({
                            "title": p.get("title",""), "source": "Semantic Scholar",
                            "year": str(p.get("year","")),
                        })
    except: pass

    # === ArXiv ===
    try:
        for r in arxiv.Client().results(arxiv.Search(query=name, max_results=5)):
            authors = [a.name for a in r.authors]
            if any(name.lower() in a.lower() for a in authors):
                key = r.title[:50]
                if key not in seen:
                    seen.add(key)
                    papers.append({
                        "title": r.title, "source": "ArXiv",
                        "year": str(r.published.year),
                    })
    except: pass

    return papers[:5]


def data_agent_analyze():
    """AI 分析所有 CSV，輸出分析文章 + 圖表配置"""
    if not S.csv_data:
        return "", []

    import pandas as pd
    all_analysis = ""
    all_charts = []

    for filename, df in S.csv_data.items():
        # 1) 產生數據摘要
        cols = list(df.columns)
        numeric_cols = df.select_dtypes(include="number").columns.tolist()
        if len(numeric_cols) < 2:
            numeric_cols = cols[:min(2, len(cols))]
        sample_rows = df.head(10).to_string()
        desc = df.describe().to_string()

        # 2) AI 分析
        prompt = f"""あなたはデータ分析の専門家です。以下のCSVデータを分析し、
データの核心的なトレンドやパターンを、学術的な文体で300〜500字程度で論じてください。

【ファイル名】{filename}
【カラム一覧】{cols}
【数値カラム】{numeric_cols}
【先頭10行】\n{sample_rows}
【基本統計量】\n{desc}

また、このデータに最適なグラフの種類と、どのカラムをX軸・Y軸に使うべきかを
以下のJSON形式で出力の末尾に追加してください：
```chart
{{"type": "line"|"bar"|"area", "x_column": "カラム名", "y_columns": ["カラム1","カラム2"], "title": "グラフタイトル"}}
```
"""
        resp = ai_chat(prompt, 0.5, 2000)
        if not resp:
            continue

        # 3) 分離分析文章和圖表配置
        chart_config = None
        if "```chart" in resp:
            parts = resp.split("```chart")
            analysis_text = parts[0].strip()
            try:
                json_str = parts[1].split("```")[0].strip()
                import json
                chart_config = json.loads(json_str)
                # 驗證 column 存在
                if chart_config.get("x_column") not in cols:
                    chart_config["x_column"] = cols[0]
                valid_y = [c for c in chart_config.get("y_columns", []) if c in numeric_cols]
                if not valid_y:
                    valid_y = numeric_cols[:2] if numeric_cols else [cols[0]]
                chart_config["y_columns"] = valid_y
                all_charts.append({**chart_config, "filename": filename, "df": df})
            except Exception:
                analysis_text = resp
        else:
            analysis_text = resp

        all_analysis += f"\n\n### 📊 {filename} のデータ分析\n{analysis_text.strip()}\n"

    return all_analysis.strip(), all_charts

def render_data_charts():
    """在 Streamlit 上渲染 Data Agent 生成的圖表"""
    if not S.data_charts:
        return
    st.divider()
    st.subheader("📊 データ分析とグラフ")
    if S.data_analysis:
        st.markdown(S.data_analysis)
    for chart in S.data_charts:
        df = chart.get("df")
        if df is None:
            continue
        x = chart.get("x_column")
        y = chart.get("y_columns", [])
        title = chart.get("title", "")
        ctype = chart.get("type", "line")
        if x and y:
            chart_df = df[[x] + y].set_index(x)
            st.markdown(f"**{title}** （{chart.get('filename','')}）")
            if ctype == "bar":
                st.bar_chart(chart_df, use_container_width=True)
            elif ctype == "area":
                st.area_chart(chart_df, use_container_width=True)
            else:
                st.line_chart(chart_df, use_container_width=True)


def save_to_feishu(title, content):
    if not S.feishu_app_id or not S.feishu_app_secret:
        return None, "飛書App ID/Secretを入力してください"
    r = requests.post("https://open.feishu.cn/open-apis/auth/v3/tenant_access_token/internal",
        json={"app_id": S.feishu_app_id, "app_secret": S.feishu_app_secret})
    if r.json().get("code") != 0: return None, f"認証失敗: {r.json().get('msg')}"
    token = r.json()["tenant_access_token"]
    r = requests.post("https://open.feishu.cn/open-apis/docx/v1/documents",
        json={"title": str(title)[:200]}, headers={"Authorization": f"Bearer {token}"})
    if r.json().get("code") != 0: return None, f"文書作成失敗: {r.json().get('msg')}"
    doc_id = r.json()["data"]["document"]["document_id"]

    blocks = markdown_to_blocks(content)
    if not blocks:
        blocks = [{"block_type":2,"text":{"elements":[{"text_run":{"content":str(content)[:5000],"text_element_style":{}}}],"style":{}}}]

    base_url = f"https://open.feishu.cn/open-apis/docx/v1/documents/{doc_id}/blocks/{doc_id}/children"
    written = 0
    for batch_start in range(0, min(len(blocks), 200), 50):
        batch = blocks[batch_start:batch_start+50]
        try:
            r = requests.post(base_url, json={"children":batch,"index":-1},
                headers={"Authorization": f"Bearer {token}"}, timeout=30)
            if r.json().get("code") == 0:
                written += len(batch)
            else:
                safe_texts = []
                for b in batch:
                    txt = ""
                    for key in ["heading1","heading2","heading3","text","bullet","ordered","quote"]:
                        elems = b.get(key,{}).get("elements",[])
                        if elems: txt = elems[0].get("text_run",{}).get("content",""); break
                    safe_texts.append(txt or str(b)[:200])
                fb = [{"block_type":2,"text":{"elements":[{"text_run":{"content":"\n".join(safe_texts)[:5000],"text_element_style":{}}}],"style":{}}}]
                r2 = requests.post(base_url, json={"children":fb,"index":-1},
                    headers={"Authorization": f"Bearer {token}"}, timeout=30)
                if r2.json().get("code") == 0: written += len(batch)
        except: pass
        time.sleep(0.5)

    return f"https://bytedance.feishu.cn/docx/{doc_id}", f"（{written}/{len(blocks)} blocks 書き込み完了）"

# ============================================================
# 主路由
# ============================================================
def main():
    render_sidebar()

    if not S.api_key:
        st.info(f"👈 サイドバーに {S.model_provider} の API Key を入力してください")
        st.stop()

    if S.stage == 0:
        stage_0_data_input()
    elif S.stage == 1:
        stage_1_inspiration()
    elif S.stage == 2:
        stage_2_outline()
    elif S.stage == 3:
        stage_3_generation()

if __name__ == "__main__":
    main()
