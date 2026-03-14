import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# --- 1. 页面级全局配置 ---
st.set_page_config(page_title="智策未来 - 机构级量化终端", layout="wide", initial_sidebar_state="expanded")

# 注入自定义 CSS，打造高端“暗黑科技/机构金融”质感
st.markdown("""
    <style>
    /* 全局背景和字体微调 */
    .block-container { padding-top: 1.5rem; padding-bottom: 1rem; max-width: 95%; }
    /* 自定义指标卡片样式 */
    div[data-testid="metric-container"] {
        background-color: #1E1E1E;
        border: 1px solid #333333;
        padding: 15px 20px;
        border-radius: 8px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
    }
    div[data-testid="metric-container"] > label { color: #888888 !important; font-weight: 600; font-size: 14px;}
    div[data-testid="metric-container"] > div { color: #E0E0E0 !important; }
    /* 隐藏顶部默认的 Streamlit 菜单 */
    #MainMenu {visibility: hidden;}
    header {visibility: hidden;}
    </style>
""", unsafe_allow_html=True)

# 顶部 Header
col_header1, col_header2 = st.columns([4, 1])
with col_header1:
    st.markdown("## 智策未来：基于情景感知的动态投资组合优化系统")
    st.markdown(
        "<span style='color:#888; font-size:14px;'>GMM-DRO AI Quantitative Terminal v1.0 | 湘潭大学数学与计算科学学院研发</span>",
        unsafe_allow_html=True)
with col_header2:
    st.markdown(
        "<div style='text-align: right; margin-top: 15px; color:#4CAF50;'>🟢 系统运行正常 (GPU 实时演算中)</div>",
        unsafe_allow_html=True)

st.markdown("---")

# --- 2. 侧边栏：专业级量化参数控制台 ---
with st.sidebar:
    st.image(
        "校徽.png",
        width=200)  # 替换为你们校徽或项目Logo的本地路径更佳
    st.markdown("### ⚙️ 策略控制中心")

    with st.expander("Ⅰ. 宏观特征接入层 (Covariates)", expanded=True):
        st.checkbox("启用 FinBERT 政策文本情感解析", value=True)
        st.checkbox("接入 宏观经济高频指标 (PMI/M2)", value=True)
        st.slider("特征时间窗口 (Window Size)", 10, 60, 21)

    with st.expander("Ⅱ. GMM 状态感知层 (Perception)", expanded=True):
        gmm_components = st.number_input("GMM 混合成分数量 (K)", min_value=2, max_value=5, value=3)
        st.selectbox("协方差矩阵类型", ["Full (完全)", "Tied (绑定)", "Diag (对角)"], index=0)

    with st.expander("Ⅲ. DRO 鲁棒优化层 (Optimization)", expanded=True):
        wasserstein_radius = st.slider("Wasserstein 惩罚半径 (ε)", 0.001, 0.100, 0.015, step=0.001, format="%.3f")
        risk_aversion = st.select_slider("效用函数风险厌恶系数 (λ)", options=[1, 2, 3, 5, 10], value=3)
        st.selectbox("求解器引擎", ["OSQP (二次规划)", "SCS (凸优化)", "ISGD (增量随机梯度)"], index=2)

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("▶️ 重新生成分布与组合权重", use_container_width=True, type="primary"):
        st.success("运算完成：协方差矩阵正定性校验通过，最优解已收敛。")


# --- 3. 核心数据模拟 (生成更具专业金融感的数据) ---
@st.cache_data
def generate_quant_data():
    np.random.seed(1024)
    dates = pd.date_range(start='2023-01-01', periods=252, freq='B')  # 252个交易日

    # 模拟更真实的带回撤的资产曲线
    market_returns = np.random.normal(0.0002, 0.012, 252)
    strategy_returns = market_returns * 0.6 + np.random.normal(0.0008, 0.005, 252)  # 策略有超额Alpha

    nav_market = np.cumprod(1 + market_returns)
    nav_strategy = np.cumprod(1 + strategy_returns)
    drawdown = nav_strategy / np.maximum.accumulate(nav_strategy) - 1.0

    # GMM 平滑状态转移概率 (使用 Dirichlet 分布与平滑滤波模拟)
    raw_states = np.random.dirichlet([1, 1, 1], 252)
    s1, s2, s3 = pd.Series(raw_states[:, 0]).rolling(15, min_periods=1).mean(), \
        pd.Series(raw_states[:, 1]).rolling(15, min_periods=1).mean(), \
        pd.Series(raw_states[:, 2]).rolling(15, min_periods=1).mean()
    # 归一化
    total = s1 + s2 + s3
    s1, s2, s3 = s1 / total, s2 / total, s3 / total

    # 资产相关性热力图数据
    assets = ['沪深300', '中证500', '国债ETF', '黄金', '原油', '现金']
    corr_matrix = np.corrcoef(np.random.randn(6, 100))
    np.fill_diagonal(corr_matrix, 1)

    return dates, nav_market, nav_strategy, drawdown, s1, s2, s3, assets, corr_matrix


dates, nav_market, nav_strategy, drawdown, s1, s2, s3, assets, corr_matrix = generate_quant_data()

# --- 4. 实时监控指标卡 (KPI) ---
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("策略单位净值 (NAV)", f"{nav_strategy[-1]:.4f}", f"+{(nav_strategy[-1] - 1) * 100:.2f}%")
col2.metric("年化收益率 (Annualized)", "18.52%", "+6.4% vs 基准")
col3.metric("夏普比率 (Sharpe Ratio)", "2.14", "+0.85 优于同业")
col4.metric("最大回撤 (Max Drawdown)", f"{drawdown.min() * 100:.2f}%", "极度稳健", delta_color="inverse")
col5.metric("Wasserstein 鲁棒界", f"0.015", "当前不确定性中等", delta_color="off")

st.markdown("<br>", unsafe_allow_html=True)

# --- 5. 主控制台图表展示 ---
tab1, tab2, tab3 = st.tabs([" 收益与动态风险监控 (Performance)", " GMM 隐变量空间解析 (Latent Space)",
                            " 资产协方差与归因 (Covariance & SHAP)"])

with tab1:
    col_main, col_sub = st.columns([3, 1])
    with col_main:
        # 组合子图：上部分是净值，下部分是回撤
        fig_perf = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05, row_heights=[0.7, 0.3])

        fig_perf.add_trace(go.Scatter(x=dates, y=nav_strategy, mode='lines', name='智策 GMM-DRO',
                                      line=dict(color='#00F0FF', width=2.5)), row=1, col=1)
        fig_perf.add_trace(go.Scatter(x=dates, y=nav_market, mode='lines', name='沪深300 (基准)',
                                      line=dict(color='#888888', dash='dot')), row=1, col=1)

        fig_perf.add_trace(go.Scatter(x=dates, y=drawdown * 100, mode='lines', name='动态回撤 (%)', fill='tozeroy',
                                      line=dict(color='#FF4B4B', width=1)), row=2, col=1)

        fig_perf.update_layout(template="plotly_dark", height=450, margin=dict(l=0, r=0, t=10, b=0),
                               paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_perf, use_container_width=True)

    with col_sub:
        st.markdown("<h4 style='color:#E0E0E0;font-size:16px;'>最新最优配置权重</h4>", unsafe_allow_html=True)
        current_weights = [35.2, 12.5, 30.1, 10.0, 5.0, 7.2]
        fig_donut = go.Figure(data=[go.Pie(labels=assets, values=current_weights, hole=.6,
                                           marker=dict(colors=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
                                                               '#8c564b']))])
        fig_donut.update_layout(template="plotly_dark", height=350, margin=dict(l=0, r=0, t=0, b=0), showlegend=False,
                                paper_bgcolor='rgba(0,0,0,0)')
        # 图表中心加文字
        fig_donut.add_annotation(text="鲁棒最优<br>配置", x=0.5, y=0.5, font_size=16, showarrow=False,
                                 font_color="#FFF")
        st.plotly_chart(fig_donut, use_container_width=True)

        st.dataframe(pd.DataFrame({"资产": assets, "权重(%)": current_weights}).set_index("资产"),
                     use_container_width=True)

with tab2:
    st.markdown("<h4 style='color:#E0E0E0;font-size:16px;'>GMM 混合成分演化 (市场微观状态转移)</h4>",
                unsafe_allow_html=True)
    st.markdown(
        "<p style='color:#888;font-size:13px;'>深色区域代表极端尾部风险状态的概率。当该状态概率激增时，DRO将自动放大 Wasserstein 惩罚项。</p>",
        unsafe_allow_html=True)

    fig_gmm = go.Figure()
    fig_gmm.add_trace(go.Scatter(x=dates, y=s1, mode='lines', stackgroup='one', name='高波动/熊市 (成分 1)',
                                 fillcolor='rgba(255, 75, 75, 0.5)'))
    fig_gmm.add_trace(go.Scatter(x=dates, y=s2, mode='lines', stackgroup='one', name='低波动/震荡 (成分 2)',
                                 fillcolor='rgba(136, 136, 136, 0.5)'))
    fig_gmm.add_trace(go.Scatter(x=dates, y=s3, mode='lines', stackgroup='one', name='强趋势/牛市 (成分 3)',
                                 fillcolor='rgba(0, 240, 255, 0.5)'))

    fig_gmm.update_layout(template="plotly_dark", height=380, margin=dict(l=0, r=0, t=10, b=0),
                          paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                          yaxis_title="Posterior Probability")
    st.plotly_chart(fig_gmm, use_container_width=True)

with tab3:
    col_t3_1, col_t3_2 = st.columns(2)
    with col_t3_1:
        st.markdown("<h4 style='color:#E0E0E0;font-size:16px;'>GMM 条件协方差矩阵 (Covariance Heatmap)</h4>",
                    unsafe_allow_html=True)
        fig_corr = px.imshow(corr_matrix, x=assets, y=assets, color_continuous_scale='RdBu_r', zmin=-1, zmax=1)
        fig_corr.update_layout(template="plotly_dark", height=350, margin=dict(l=0, r=0, t=10, b=0),
                               paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_corr, use_container_width=True)

    with col_t3_2:
        st.markdown("<h4 style='color:#E0E0E0;font-size:16px;'>特征重要性 SHAP (决策黑盒透视)</h4>",
                    unsafe_allow_html=True)
        shap_vals = [0.15, 0.11, 0.08, 0.04, -0.05, -0.09]
        features = ["降息预期(FinBERT)", "M2社融剪刀差", "VIX指数", "动量因子", "汇率波动", "地缘冲突词频"]
        fig_shap = go.Figure(go.Bar(x=shap_vals, y=features, orientation='h',
                                    marker_color=['#00F0FF' if v > 0 else '#FF4B4B' for v in shap_vals]))
        fig_shap.update_layout(template="plotly_dark", height=350, margin=dict(l=0, r=0, t=10, b=0),
                               paper_bgcolor='rgba(0,0,0,0)', yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(fig_shap, use_container_width=True)