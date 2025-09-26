
# app.py
# Org Health Analyzer — Spans & Layers (LLM + Perf2024 integration)

import os, json
from collections import defaultdict, deque

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Org Health Analyzer — Spans & Layers", layout="wide")
st.title("🧠 Org Health Analyzer — Spans & Layers")
st.caption(
    "Upload your roster (Excel/CSV). If present, the app will use an OrgEdges sheet for reporting lines "
    "and Principles for default targets. Optional: generate an AI narrative and use 2024 performance to filter candidates."
)

# ---------------- LLM helpers -----------------

def get_llm_client():
    try:
        import openai  # noqa: F401
    except Exception:
        return None, None, None
    azure_key = os.environ.get('AZURE_OPENAI_API_KEY') or st.secrets.get('AZURE_OPENAI_API_KEY', None)
    azure_ep  = os.environ.get('AZURE_OPENAI_ENDPOINT') or st.secrets.get('AZURE_OPENAI_ENDPOINT', None)
    azure_ver = os.environ.get('AZURE_OPENAI_API_VERSION') or st.secrets.get('AZURE_OPENAI_API_VERSION', None)
    azure_dep = os.environ.get('AZURE_OPENAI_DEPLOYMENT') or st.secrets.get('AZURE_OPENAI_DEPLOYMENT', None)
    if azure_key and azure_ep and azure_ver and azure_dep:
        from openai import AzureOpenAI
        client = AzureOpenAI(api_key=azure_key, api_version=azure_ver, azure_endpoint=azure_ep)
        return 'azure', client, azure_dep
    openai_key = os.environ.get('OPENAI_API_KEY') or st.secrets.get('OPENAI_API_KEY', None)
    if openai_key:
        from openai import OpenAI
        client = OpenAI(api_key=openai_key)
        return 'openai', client, 'gpt-4o-mini'
    return None, None, None


def build_findings(emp, below_min, above_max, single_report, dup_titles, *,
                   n_people, n_managers, manager_ratio, avg_span, median_span,
                   max_depth, min_span, max_span, max_layers_target):
    def topn_names(df, n=5):
        if df is None or len(df) == 0:
            return []
        label = 'FullName' if 'FullName' in df.columns else 'EmployeeID'
        rows = df.head(n)[[label, 'DirectReports']].to_dict(orient='records')
        return [f"{r[label]} ({r['DirectReports']})" for r in rows]
    findings = {
        'kpis': {
            'headcount': int(n_people),
            'managers': int(n_managers),
            'manager_ratio': f"{manager_ratio:.0%}",
            'avg_span': round(float(avg_span), 2),
            'median_span': round(float(median_span), 2),
            'max_depth': int(max_depth),
            'targets': {'min_span': int(min_span), 'max_span': int(max_span), 'max_layers': int(max_layers_target)},
        },
        'issues': {
            'below_min_sample': topn_names(below_min.sort_values('DirectReports'), 5) if len(below_min) else [],
            'above_max_sample': topn_names(above_max.sort_values('DirectReports', ascending=False), 5) if len(above_max) else [],
            'single_report_sample': topn_names(single_report, 5) if len(single_report) else [],
            'duplicate_titles_top': dup_titles.sort_values('Count', ascending=False).head(5).to_dict(orient='records') if len(dup_titles) else [],
        },
    }
    return findings


def draft_narrative_fallback(findings: dict) -> str:
    k = findings['kpis']; issues = findings['issues']
    lines = []
    lines.append(
        f"**Org health snapshot.** Headcount {k['headcount']}, managers {k['managers']} "
        f"({k['manager_ratio']}), average span {k['avg_span']} (median {k['median_span']}), "
        f"max depth {k['max_depth']} vs target ≤ {k['targets']['max_layers']}."
    )
    if issues.get('above_max_sample'):
        lines.append(f"**Over-spanned teams** (>{k['targets']['max_span']}): " + ", ".join(issues['above_max_sample']))
    if issues.get('below_min_sample'):
        lines.append(f"**Under-spanned managers** (<{k['targets']['min_span']}): " + ", ".join(issues['below_min_sample']))
    if issues.get('single_report_sample'):
        lines.append("**Single-report managers**: " + ", ".join(issues['single_report_sample']))
    if issues.get('duplicate_titles_top'):
        t = issues['duplicate_titles_top'][0]
        lines.append(f"**Role duplication** example: Manager {t['ManagerID']} has {t['Count']} '{t['JobRole']}' titles—check scope/overlap.")
    lines.append("**Actions (draft):** 1) Split or add a lead layer; 2) Merge or repurpose under-spanned roles; 3) Review duplicates; 4) Keep ≤ target layers.")
    return "\n".join(lines)


def draft_narrative_with_llm(findings: dict, bullets: bool = True) -> str:
    provider, client, model = get_llm_client()
    if client is None:
        return draft_narrative_fallback(findings)
    style = 'bullet' if bullets else 'short paragraph'
    prompt = (
        "You are an Org Design advisor. Create a " + style + " narrative summary for an executive. "
        "Use neutral, actionable language. Include 3–5 clear actions.\n\n"
        "FINDINGS (JSON):\n" + json.dumps(findings, indent=2) + "\n\n"
        "GUIDANCE:\n"
        "- Emphasize that span targets are context-dependent (no universal magic number).\n"
        "- Tie recommendations to decision speed, managerial capacity, and cost.\n"
        "- Be specific (reference the min/max span and layer targets when relevant).\n"
        "- Avoid naming individuals if possible; refer to roles/teams unless necessary.\n"
    )
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a concise, pragmatic organizational design expert."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.2,
            max_tokens=450,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        return draft_narrative_fallback(findings) + f"\n\n_(LLM call failed: {e})_"

# ---------------- Sidebar controls -----------------
with st.sidebar:
    st.header("Upload")
    up = st.file_uploader("Upload Excel/CSV", type=["xlsx","xls","csv"]) 
    st.markdown("---")
    st.header("Targets (tune per context)")
    min_span = st.number_input("Min span target", 0, 50, 4)
    max_span = st.number_input("Max span target", 0, 100, 12)
    max_layers_target = st.number_input("Max layers target (head→frontline)", 1, 50, 6)
    st.markdown("---")
    st.header("Performance filters")
    protect_thresh = st.slider("Protect performers rated ≥", 1, 5, 4)
    perf_weight = st.slider("Performance weight", 0.0, 2.0, 1.0, 0.1, help="Higher = performance matters more in redundancy score")
    st.markdown("---")
    st.subheader("Narrative summary (AI)")
    try:
        import openai as _openai
        openai_version = getattr(_openai, '__version__', '-')
    except Exception:
        openai_version = '-'
    prov, _client, model = get_llm_client()
    st.caption(f"Provider: {prov or 'none'} | Model: {model or '-'} | openai: {openai_version}")
    bullets = st.checkbox("Bullet style", value=True)
    gen_clicked = st.button("Generate summary")

# ---------------- Data & analytics -----------------
if up is None:
    st.info("Upload a file to run the analysis. You can use the sample in data/.")
else:
    @st.cache_data(show_spinner=False)
    def load_any(file):
        if file.name.lower().endswith('.csv'):
            df = pd.read_csv(file)
            return {'Employees': df}
        xl = pd.ExcelFile(file)
        return {s: xl.parse(s) for s in xl.sheet_names}

    sheets = load_any(up)

    # Helpers
    def _standardize(df: pd.DataFrame) -> pd.DataFrame:
        for c in df.columns:
            if df[c].dtype == object:
                df[c] = df[c].astype(str).str.strip()
        return df
    def pick(name: str):
        for k in sheets:
            if name.lower() in k.lower():
                return _standardize(sheets[k].copy())
        return None

    employees = pick('employees')
    edges = pick('orgedges')
    principles = pick('principles')

    if employees is None:
        st.error('No Employees sheet/table found. Include at least EmployeeID and (OrgEdges or ManagerID).')
        st.stop()

    employees['EmployeeID'] = employees['EmployeeID'].astype(str)
    if 'ManagerID' in employees.columns:
        employees['ManagerID'] = employees['ManagerID'].astype(str)

    if edges is not None:
        edges['EmployeeID'] = edges['EmployeeID'].astype(str)
        edges['ManagerID'] = edges['ManagerID'].astype(str)
        mgr_counts = edges.groupby('ManagerID')['EmployeeID'].count().rename('DirectReports')
    else:
        if 'ManagerID' not in employees.columns:
            st.error('No OrgEdges sheet and no ManagerID column in Employees.')
            st.stop()
        mgr_counts = employees.groupby('ManagerID')['EmployeeID'].count().rename('DirectReports')

    emp = employees.merge(mgr_counts, how='left', left_on='EmployeeID', right_index=True)
    emp['DirectReports'] = emp['DirectReports'].fillna(0).astype(int)
    emp['IsManager'] = emp['DirectReports'] > 0

    # Depth
    if edges is not None:
        parent_of = defaultdict(set)
        for _, r in edges.iterrows():
            parent_of[r['ManagerID']].add(r['EmployeeID'])
        children = set(edges['EmployeeID']); parents = set(edges['ManagerID'])
        roots = sorted(list(parents - children)) or []
    else:
        parent_of = defaultdict(set)
        for _, r in employees.dropna(subset=['ManagerID']).iterrows():
            parent_of[r['ManagerID']].add(r['EmployeeID'])
        roots = emp.loc[~emp['ManagerID'].isin(emp['EmployeeID']), 'EmployeeID'].unique().tolist()

    depth = {eid: None for eid in emp['EmployeeID']}
    for r in roots:
        if r in depth and depth[r] is None:
            depth[r] = 0
        q = deque([r])
        while q:
            cur = q.popleft()
            for ch in parent_of.get(cur, []):
                if depth.get(ch) is None:
                    depth[ch] = (depth.get(cur, 0) or 0) + 1
                    q.append(ch)
    for k in depth:
        if depth[k] is None: depth[k] = 0
    emp['Depth'] = emp['EmployeeID'].map(depth).fillna(0).astype(int)

    # KPIs
    n_people = len(emp)
    manager_df = emp[emp['IsManager']]
    n_managers = len(manager_df)
    manager_ratio = (n_managers / n_people) if n_people else 0
    avg_span = manager_df['DirectReports'].mean() if n_managers else 0
    median_span = manager_df['DirectReports'].median() if n_managers else 0
    max_depth = int(emp['Depth'].max())

    # Flags
    below_min = manager_df[manager_df['DirectReports'] < min_span]
    above_max = manager_df[manager_df['DirectReports'] > max_span]
    single_report = manager_df[manager_df['DirectReports'] == 1]

    # Duplicate titles under same manager
    if edges is not None and 'JobRole' in employees.columns:
        child_roles = edges.merge(employees[['EmployeeID','JobRole','FullName' if 'FullName' in employees.columns else 'EmployeeID']], on='EmployeeID', how='left')
        dup_titles = (child_roles.groupby(['ManagerID','JobRole'])['EmployeeID']
                                .count().reset_index(name='Count'))
        dup_titles = dup_titles[dup_titles['Count'] >= 2].sort_values('Count', ascending=False)
    else:
        child_roles = None
        dup_titles = pd.DataFrame(columns=['ManagerID','JobRole','Count'])

    # Dashboard
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Headcount", f"{n_people:,}")
    k2.metric("Managers", f"{n_managers:,}", delta=f"{manager_ratio:.0%} of org")
    k3.metric("Avg span (managers)", f"{avg_span:.2f}", delta=f"median {median_span:.0f}")
    k4.metric("Max depth (layers)", f"{max_depth}", delta=f"Target ≤ {max_layers_target}")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Distribution: direct reports per manager")
        if n_managers:
            fig = px.histogram(manager_df, x='DirectReports', nbins=15, opacity=0.9, color_discrete_sequence=['#2a9d8f'])
            fig.add_vline(x=min_span, line_dash='dash', line_color='orange', annotation_text=f"min {min_span}")
            fig.add_vline(x=max_span, line_dash='dash', line_color='red', annotation_text=f"max {max_span}")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.write("No managers detected.")
    with c2:
        st.subheader("Headcount by layer (depth)")
        layers = emp.groupby('Depth')['EmployeeID'].count().reset_index(name='Headcount')
        fig2 = px.bar(layers, x='Depth', y='Headcount', color_discrete_sequence=['#264653'])
        fig2.add_vline(x=max_layers_target, line_dash='dash', line_color='red', annotation_text=f"target ≤ {max_layers_target}")
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Potential issues & opportunities")
    colA, colB = st.columns(2)
    with colA:
        st.write("**Managers below min span** (validate need)")
        st.dataframe(below_min[['EmployeeID', 'FullName' if 'FullName' in below_min.columns else 'EmployeeID', 'JobRole' if 'JobRole' in below_min.columns else 'IsManager', 'DirectReports']].reset_index(drop=True))
        st.write("**Managers above max span** (consider splitting)")
        st.dataframe(above_max[['EmployeeID', 'FullName' if 'FullName' in above_max.columns else 'EmployeeID', 'JobRole' if 'JobRole' in above_max.columns else 'IsManager', 'DirectReports']].reset_index(drop=True))
    with colB:
        st.write("**Single‑report managers** (candidates to merge)")
        st.dataframe(single_report[['EmployeeID', 'FullName' if 'FullName' in single_report.columns else 'EmployeeID', 'JobRole' if 'JobRole' in single_report.columns else 'IsManager', 'DirectReports']].reset_index(drop=True))
        st.write("**Duplicate titles within same manager** (check redundancy)")
        st.dataframe(dup_titles.reset_index(drop=True))

    # Auto‑recommendations
    recs = []
    if max_depth > max_layers_target:
        recs.append(f"Reduce layers: current max depth {max_depth} exceeds target {max_layers_target}; focus on middle layers for consolidation.")
    for _, r in below_min.iterrows():
        nm = r.get('FullName', r['EmployeeID'])
        recs.append(f"{nm} has a narrow span of {int(r['DirectReports'])} (< {min_span}) — validate need for a distinct manager role or merge scope.")
    for _, r in above_max.iterrows():
        nm = r.get('FullName', r['EmployeeID'])
        recs.append(f"{nm} has {int(r['DirectReports'])} direct reports (> {max_span}) — consider adding a lead layer or splitting scope.")
    for _, r in dup_titles.head(20).iterrows():
        recs.append(f"Manager {r['ManagerID']} has {int(r['Count'])} '{r['JobRole']}' roles — assess overlap or broaden job scopes.")

    st.subheader("Recommendations (auto‑generated)")
    if recs:
        for r in recs[:50]:
            st.write("- ", r)
    else:
        st.success("No major structural flags detected based on current thresholds.")


    # ---------- Redundancy candidates (with performance) ----------
    st.subheader("Redundancy candidates (with performance)")
    if child_roles is not None and not dup_titles.empty:
        # Build a safe employee slice with unique columns
        emp_safe = employees.copy()
        if 'FullName' not in emp_safe.columns:
            emp_safe['FullName'] = emp_safe['EmployeeID']
        if 'Perf2024' not in emp_safe.columns:
            emp_safe['Perf2024'] = pd.NA
        if 'JobRole' not in emp_safe.columns:
            st.info("Employees.JobRole not found — cannot compute duplicate-role candidates.")
        else:
            emp_sl = emp_safe[['EmployeeID','JobRole','FullName','Perf2024']].copy()

            # Join: rely on ManagerID from edges (avoid ManagerID from employees to prevent duplicate columns)
            roles = edges.merge(emp_sl, on='EmployeeID', how='left')

            # Roles considered duplicate under same manager
            dup_keys = set(tuple(x) for x in dup_titles[['ManagerID','JobRole']].itertuples(index=False, name=None))
            roles['IsDuplicateRole'] = roles.apply(lambda r: (r['ManagerID'], r['JobRole']) in dup_keys, axis=1)

            # Structure score: duplicates + over-spanned manager
            roles['StructureScore'] = 0.0
            roles.loc[roles['IsDuplicateRole'], 'StructureScore'] += 1.0
            over_mgrs = set(above_max['EmployeeID'])
            roles['MgrOverSpan'] = roles['ManagerID'].isin(over_mgrs)
            roles.loc[roles['MgrOverSpan'], 'StructureScore'] += 0.5

            # Performance penalty
            if 'Perf2024' in roles.columns:
                perf_pen_map = {1: 1.0, 2: 0.6, 3: 0.3, 4: 0.0, 5: 0.0}
                roles['PerfPenalty'] = roles['Perf2024'].map(perf_pen_map).fillna(0.0) * perf_weight
                protect_mask = roles['Perf2024'] >= protect_thresh
            else:
                roles['PerfPenalty'] = 0.0
                protect_mask = pd.Series([False]*len(roles))

            roles['RedundancyScore'] = roles['StructureScore'] + roles['PerfPenalty']

            # Candidate filter
            candidates = roles[(roles['IsDuplicateRole'] | roles['MgrOverSpan']) & ~protect_mask].copy()
            show_cols = ['EmployeeID','FullName','ManagerID','JobRole','Perf2024','IsDuplicateRole','MgrOverSpan','StructureScore','PerfPenalty','RedundancyScore']
            show_cols = [c for c in show_cols if c in candidates.columns]
            candidates = candidates.sort_values(['RedundancyScore', 'Perf2024' if 'Perf2024' in candidates.columns else 'EmployeeID'], ascending=[False, True])
            st.dataframe(candidates[show_cols].reset_index(drop=True))

            st.download_button(
                label="Download candidates (.csv)",
                data=candidates.to_csv(index=False).encode('utf-8'),
                file_name='redundancy_candidates.csv',
                mime='text/csv'
            )
    else:
        st.info("Insufficient data to compute candidates (need OrgEdges + Employees.JobRole and at least some duplicate roles).")
    # ---- Narrative generation ----
    if gen_clicked:
        findings = build_findings(
            emp=emp,
            below_min=below_min,
            above_max=above_max,
            single_report=single_report,
            dup_titles=dup_titles,
            n_people=n_people,
            n_managers=n_managers,
            manager_ratio=manager_ratio,
            avg_span=avg_span,
            median_span=median_span,
            max_depth=max_depth,
            min_span=min_span,
            max_span=max_span,
            max_layers_target=max_layers_target,
        )
        with st.spinner("Drafting narrative…"):
            summary_md = draft_narrative_with_llm(findings, bullets=bullets)
        st.markdown(summary_md)

st.caption(
    "Note: Directional diagnostic only. Tune thresholds by function and consider work complexity, "
    "decision rights, and risk before changing org design."
)
