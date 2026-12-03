import streamlit as st
import pandas as pd
import joblib
import numpy as np
import time
import os
import plotly.express as px
from stmol import showmol
from data import get_database
from utils import fetch_pdb, render_3d_molecule, check_lipinski, create_admet_radar, classify_potential
from scipy.optimize import minimize

 #1. CẤU HÌNH TRANG.
st.set_page_config(
    page_title="PhytoInsight Platform | Nền tảng tin sinh học",
    layout="wide",
    page_icon="🪷",
    initial_sidebar_state="expanded"
)

if 'visited' not in st.session_state:
    intro_placeholder = st.empty()
    with intro_placeholder.container():
        st.markdown(
            """
            <style>
            @keyframes floatUpSlow {
                0% { transform: translateY(100vh) scale(0.7); opacity: 0; }
                20% { opacity: 1; }
                80% { opacity: 1; }
                100% { transform: translateY(-100vh) scale(1.5); opacity: 0; }
            }
            @keyframes floatLeaf {
                0% { transform: translateY(100vh) translateX(0) rotate(0deg); opacity: 0; }
                20% { opacity: 0.8; }
                50% { transform: translateY(50vh) translateX(50px) rotate(45deg); }
                100% { transform: translateY(-100vh) translateX(-50px) rotate(90deg); opacity: 0; }
            }
            @keyframes fadeIn { from { opacity: 0; } to { opacity: 1; } }

            .lotus-overlay {
                position: fixed;
                top: 0; left: 0; width: 100vw; height: 100vh;
                background-color: white;
                z-index: 9999;
                display: flex;
                flex-direction: column;
                justify-content: center;
                align-items: center;
                overflow: hidden;
            }
            .main-icons {
                font-size: 130px;
                animation: floatUpSlow 5s ease-in-out forwards;
                filter: drop-shadow(0 0 15px rgba(255, 105, 180, 0.4));
            }
            .leaf {
                position: absolute;
                font-size: 50px;
                animation: floatLeaf 6s ease-in-out infinite;
                opacity: 0;
            }
            .lotus-text {
                margin-top: 50px;
                color: #FF69B4;
                font-family: 'Segoe UI', Arial, sans-serif;
                font-weight: bold;
                font-size: 28px;
                letter-spacing: 3px;
                text-align: center;
                animation: fadeIn 2s ease-out 1s both;
            }
            </style>
            
            <div class="lotus-overlay">
                <div class="leaf" style="left: 15%; animation-delay: 0s;">🍃</div>
                <div class="leaf" style="left: 80%; animation-delay: 1.5s;">🍃</div>
                <div class="main-icons">🪷 🧬</div>
                <div class="lotus-text">NỀN TẢNG TIN SINH HỌC PHYTOINSIGHT PLATFORM</div>
            </div>
            """, 
            unsafe_allow_html=True 
        )
        time.sleep(5)
    intro_placeholder.empty()
    st.session_state['visited'] = True


st.title("☘️🖥️PHYTOINSIGHT PLATFORM")
st.markdown("<p style='font-size: 1.15em; color: #555; font-style: italic; margin-top: -15px; line-height: 1.4;'>Nền tảng tin sinh học  tích hợp dữ liệu nghiên cứu tương tác Alkaloid từ sen hướng đích enzyme AChE và BACE1 trong nghiên cứu Alzheimer và tính toán đa chất</p>", unsafe_allow_html=True)
st.divider()

# --- 4. KHỞI TẠO DỮ LIỆU ---
try:
    from data import get_database
    df = get_database()
except ImportError:
    # Backup nếu không tìm thấy file data.py (Dành cho chạy test)
    df = pd.DataFrame({
        'Name': ['Roemerine', 'Nuciferine'],
        'MW': [279.33, 295.38],
        'LogP': [3.1, 3.5],
        'HBD': [0, 0],
        'HBA': [3, 3],
        'Formula': ['C18H17NO2', 'C19H21NO2']
    })

if 'selected_compound' not in st.session_state:
    st.session_state.selected_compound = "Roemerine"

# --- 5. SIDEBAR ---
st.sidebar.markdown("<div style='text-align: center;'>", unsafe_allow_html=True)

logo_paths = [
    "AlkaLotus/Logo_HungVuong.png.png", 
    "Logo_HungVuong.png.png",
    "AlkaLotus/Logo_HungVuong.png",
    "Logo_HungVuong.png"
]

logo_found = False
for path in logo_paths:
    if os.path.exists(path):
        st.sidebar.image(path, width=130)
        logo_found = True
        break

if not logo_found:
    github_logo_url = "https://raw.githubusercontent.com/giaan9417-rgb/AlkaLotus-Predictor/main/AlkaLotus/Logo_HungVuong.png.png"
    st.sidebar.image(github_logo_url, width=130)

st.sidebar.markdown(
    """
    <p style='font-size: 1em; font-weight: bold; color: #2E2E2E; margin-top: 5px; margin-bottom: 0px;'>
        Trường THPT Chuyên Hùng Vương
    </p>
    <p style='font-size: 0.8em; color: #666;'>TP. HỒ CHÍ MINH</p>
    """, 
    unsafe_allow_html=True
)
st.sidebar.markdown("</div>", unsafe_allow_html=True)
st.sidebar.divider()

st.sidebar.title("☘️ PhytoInsight Platform.")
st.sidebar.markdown("<div style='text-align: justify; font-size: 0.9em;'><b>Nền tảng tin sinh học</b>  tích hợp dữ liệu nghiên cứu tương tác Alkaloid từ sen hướng đích enzyme AChE và BACE1 trong nghiên cứu Alzheimer và tính toán đa chất..</div>", unsafe_allow_html=True)

st.sidebar.divider()
page = st.sidebar.radio(
    "Danh mục hệ thống",
    [
        "1. Thư viện Alkaloid",
        "2. Mô phỏng Docking 3D",
        "3. Phân tích & Xuất báo cáo",
        "4. Phân tích cấu trúc",
        "5. Tối ưu dung môi",
        "6. Động học chiết tách",
        "7. Dự toán quy mô & kinh tế"
    ]
)
st.sidebar.divider()
st.sidebar.caption("👨‍ Học sinh: **Quách Gia An**")
st.sidebar.caption("🏫 Đơn vị: **Lớp 11-K30 - THPT Chuyên Hùng Vương**")

# --- 6. MODULE 1: DATABASE EXPLORER ---
if page == "1. Thư viện Alkaloid":
    st.title("📚 Thư viện số hóa Alkaloid")
    
    # --- PHẦN HƯỚNG DẪN TỔNG QUAN ---
    with st.sidebar:
        st.header("📖 Hướng dẫn Module 1")
        st.info("""
        **Mục tiêu:** Tra cứu và sàng lọc các Alkaloid từ Sen dựa trên các tiêu chuẩn hóa dược quốc tế.
        
        **Các bước thực hiện:**
        1. **Lọc dữ liệu:** Sử dụng bộ lọc Lipinski để chọn ra các chất có khả năng làm thuốc cao nhất.
        2. **Quan sát Heatmap:** Tìm các ô màu hồng đậm - đó là các chất có ái lực liên kết mạnh nhất với Enzyme.
        3. **Chọn chất:** Chọn 1 hợp chất cụ thể để hệ thống ghi nhớ và phân tích sâu ở Module sau.
        """)

    if 'MW' in df.columns:
        df = df.rename(columns={'MW': 'Molecular Weight'})
    
    # --- HƯỚNG DẪN VỀ QUY TẮC LIPINSKI ---
    st.subheader("🔍 Bộ lọc sàng lọc thuốc thông minh")
    with st.expander("❓ Quy tắc Lipinski (Rule of 5) là gì?", expanded=False):
        st.write("""
        Đây là quy tắc vàng trong hóa dược để đánh giá một hợp chất có khả năng hấp thụ tốt khi dùng đường uống hay không:
        - **MW < 500:** Kích thước vừa phải để dễ di chuyển qua màng tế bào.
        - **LogP < 5:** Độ tan trong dầu phù hợp để thấm qua màng chất béo.
        - **HBD < 5 & HBA < 10:** Giới hạn liên kết Hydro để phân tử không quá cồng kềnh khi liên kết với nước.
        """)

    # --- KHU VỰC BỘ LỌC ---
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4)
        mw_f = c1.checkbox("MW < 500", value=True, help="Lọc các phân tử nhỏ gọn")
        lp_f = c2.checkbox("LogP < 5", value=True, help="Lọc các chất có độ tan dầu lý tưởng")
        hbd_f = c3.checkbox("H-Donor < 5", value=True)
        hba_f = c4.checkbox("H-Acceptor < 10", value=True)
    
    filtered_df = df.copy()
    
    if mw_f: filtered_df = filtered_df[filtered_df['Molecular Weight'] < 500]
    if lp_f: filtered_df = filtered_df[filtered_df['LogP'] < 5]
    if hbd_f: filtered_df = filtered_df[filtered_df['HBD'] < 5]
    if hba_f: filtered_df = filtered_df[filtered_df['HBA'] < 10]
    
    st.dataframe(
        filtered_df[['Name', 'Formula', 'Molecular Weight', 'LogP', 'HBD', 'HBA']], 
        use_container_width=True,
        column_config={
            "Name": "Tên hợp chất",
            "Formula": "Công thức",
            "Molecular Weight": st.column_config.NumberColumn("MW", format="%.2f g/mol")
        }
    )

    # --- TÍNH NĂNG 1: HEATMAP PHÂN TÍCH TỔNG QUAN ---
    st.markdown("### 🌡️ Phân tích Ái lực liên kết (Binding Affinity)")
    st.caption("🔍 **Hướng dẫn:** Biểu đồ này so sánh khả năng ức chế của các chất lên 2 đích đến Alzheimer (AChE và BACE1).")
    
    if not filtered_df.empty:
        heatmap_data = filtered_df[['Name', 'dG_BACE1', 'dG_AChE']].set_index('Name')
        
        fig_heat = px.imshow(
            heatmap_data.T, 
            labels=dict(x="HỢP CHẤT", y="MỤC TIÊU", color="ΔG (kcal/mol)"),
            color_continuous_scale='RdPu_r', 
            text_auto=True, 
            aspect="auto"
        )
        
        fig_heat.update_layout(height=350, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig_heat, use_container_width=True)
        st.info("💡 **Các chất có số âm lớn (màu hồng đậm) đó là những ứng viên có tiềm năng ức chế enzyme cao nhất.")
    else:
        st.warning("⚠️ Không có hợp chất nào thỏa mãn bộ lọc hiện tại. Hãy nới lỏng các điều kiện Lipinski.")

    st.divider()

    # --- CHỌN HỢP CHẤT MỤC TIÊU  ---
    st.subheader("🎯 Chọn đối tượng nghiên cứu")
    compounds = df['Name'].tolist()
    
    # Kiểm tra nếu chất trong session_state không còn tồn tại trong list mới
    if st.session_state.selected_compound not in compounds:
        st.session_state.selected_compound = compounds[0]
        
    current_idx = compounds.index(st.session_state.selected_compound)
    
    choice = st.selectbox("Chọn hợp chất để chuyển tiếp dữ liệu sang Module sau:", 
                          compounds, index=current_idx)
    
    if choice != st.session_state.selected_compound:
        st.session_state.selected_compound = choice
        st.success(f"Đã chọn **{choice}**. Dữ liệu đã sẵn sàng ở các Module sau!")
        st.rerun() 

# --- MODULE 2: VIRTUAL DOCKING LAB ---
elif page == "2. Mô phỏng Docking 3D":
    st.title("🔬 Virtual Docking Lab (In Silico)")

    # --- SIDEBAR HƯỚNG DẪN ---
    with st.sidebar:
        st.header("🎮 Điều khiển mô hình 3D")
        st.info("""
        **Thao tác chuột:**
        - **Xoay:** Nhấn giữ chuột trái và di chuyển.
        - **Phóng to/Thu nhỏ:** Sử dụng con lăn chuột.
        - **Di chuyển (Pan):** Nhấn giữ chuột phải.

        **Thành phần mô hình:**
        - **Protein:** Cấu trúc enzyme đích.
        - **Ligand:** Phân tử Alkaloid được khảo sát.
        - **Binding Site:** Vùng gắn kết của protein.
        """)
        st.divider()
        st.caption(
            "Dữ liệu docking được tổng hợp từ kết quả nghiên cứu "
            "và phân tích tương tác phân tử."
        )

    # --- DATABASE AFFINITY ---
    # Đơn vị: kcal/mol
    alkaloid_db = {
        "Nuciferine": {
            "BACE1": {"dg": -8.3},
            "AChE": {"dg": -8.2},
        },
        "Nornuciferine": {
            "BACE1": {"dg": -8.3},
            "AChE": {"dg": -8.1},
        },
        "Roemerine": {
            "BACE1": {"dg": -9.0},
            "AChE": {"dg": -8.6},
        },
        "Pronuciferine": {
            "BACE1": {"dg": -8.6},
            "AChE": {"dg": -8.6},
        },
        "Liensinine": {
            "BACE1": {"dg": -9.6},
            "AChE": {"dg": -7.5},
        },
        "Neferine": {
            "BACE1": {"dg": -9.0},
            "AChE": {"dg": -7.5},
        },
        "Isoliensinine": {
            "BACE1": {"dg": -9.6},
            "AChE": {"dg": -7.7},
        },
    }

    # --- CÁC TƯƠNG TÁC ĐÃ ĐƯỢC ĐỐI CHIẾU ---
    # Chỉ hiển thị những tương tác có dữ liệu xác nhận.
    interaction_db = {
        "Roemerine": {
            "AChE": [
                ("Liên kết hydrogen thông thường", "Tyr72"),
                ("Liên kết hydrogen C–H", "Ser293"),
                ("Tương tác π–π", "Trp286"),
                ("Tương tác π–Alkyl", "Tyr72, Trp286"),
            ],
        },
        "Liensinine": {
            "BACE1": [
                ("Tương tác π–Anion", "Asp32"),
                ("Tương tác π–π", "Tyr71"),
                ("Liên kết hydrogen thông thường", "Thr232"),
                ("Liên kết hydrogen C–H", "Tyr71, Gln73, Thr231"),
            ],
        },
        "Isoliensinine": {
            "BACE1": [
                ("Tương tác π–Anion", "Asp32"),
            ],
        },
    }

    controls = {
        "BACE1": {
            "name": "Verubecestat",
            "dg": -8.5,
            "interactions": [
                ("Liên kết hydrogen thông thường", "Asp32, Gly230, Thr232"),
            ],
        },
        "AChE": {
            "name": "Donepezil",
            "dg": -7.9,
            "interactions": [
                ("Liên kết hydrogen thông thường", "His287"),
                ("Liên kết hydrogen C–H", "Ser293, Leu289, Tyr341"),
                ("Tương tác π–π", "Trp286"),
                ("Tương tác π–Alkyl", "Trp286"),
            ],
        },
    }

    tab_view, tab_compare = st.tabs(
        [
            "🔍 Chi tiết tương tác 3D",
            "⚖️ So sánh đối chứng",
        ]
    )

    # =========================================================
    # TAB 1: CHI TIẾT DOCKING
    # =========================================================
    with tab_view:
        st.subheader("🖥️ Trình diễn tương tác phân tử")
        st.caption(
            "Khảo sát cấu trúc và các tương tác phân tử giữa Alkaloid "
            "với hai enzyme mục tiêu AChE và BACE1."
        )

        target = st.radio(
            "Chọn enzyme mục tiêu:",
            ["BACE1 (Protein 4XXS)", "AChE (Protein 7D9O)"],
            horizontal=True,
        )

        p_key = "BACE1" if "BACE1" in target else "AChE"
        pdb_id = "4XXS" if p_key == "BACE1" else "7D9O"

        selected = st.session_state.get(
            "selected_compound", "Roemerine"
        )

        if selected not in alkaloid_db:
            selected = "Roemerine"

        data = alkaloid_db[selected][p_key]

        c1, c2 = st.columns([1, 2.5])

        # --- CỘT THÔNG TIN ---
        with c1:
            with st.container(border=True):
                st.markdown(f"### 🧪 {selected}")
                st.write(f"Protein mục tiêu: **{p_key}**")

                hl = st.toggle(
                    "Hiện Binding Site",
                    value=True,
                    help="Làm nổi bật vùng gắn kết trên cấu trúc protein.",
                )

                st.divider()
                st.markdown("**📊 Kết quả Docking:**")

                st.metric(
                    "Năng lượng liên kết dự đoán (ΔG)",
                    f"{data['dg']:.1f} kcal/mol",
                    help=(
                        "Giá trị Affinity do AutoDock Vina dự đoán. "
                        "Giá trị càng âm thể hiện kết quả docking "
                        "thuận lợi hơn trong cùng điều kiện mô phỏng."
                    ),
                )

                st.caption(
                    "Đây là kết quả mô phỏng docking, không phải "
                    "bằng chứng trực tiếp về khả năng ức chế enzyme."
                )

                st.divider()
                st.markdown("**🔗 Các tương tác phân tử:**")

                interactions = interaction_db.get(
                    selected, {}
                ).get(p_key, [])

                if interactions:
                    for interaction_type, residue in interactions:
                        st.markdown(
                            f"- **{interaction_type}:** `{residue}`"
                        )
                else:
                    st.info(
                        "Chưa có dữ liệu tương tác được xác nhận "
                        "để hiển thị cho tổ hợp này."
                    )

        # --- CỘT MÔ HÌNH 3D ---
        with c2:
            with st.container(border=True):
                st.markdown("**🧬 Cấu trúc protein 3D**")

                with st.spinner(
                    "Đang tải cấu trúc protein từ thư viện PDB..."
                ):
                    pdb_string = fetch_pdb(pdb_id)

                    if pdb_string:
                        showmol(
                            render_3d_molecule(
                                pdb_string,
                                highlight_site=hl
                            ),
                            height=500,
                            width=700,
                        )
                    else:
                        st.warning(
                            "Không thể tải cấu trúc protein. "
                            "Vui lòng kiểm tra kết nối mạng."
                        )

                st.caption(
                    f"Cấu trúc protein {pdb_id} "
                    f"({p_key}) được sử dụng trong nghiên cứu."
                )

        st.info(
            "Lưu ý: Các kiểu tương tác được liệt kê dựa trên kết quả "
            "phân tích cấu trúc phân tử. Không suy rộng tương tác "
            "cho những tổ hợp chưa được xác nhận."
        )

    # =========================================================
    # TAB 2: SO SÁNH VỚI CHẤT ĐỐI CHỨNG
    # =========================================================
    with tab_compare:
        st.subheader("⚖️ So sánh với chất đối chứng")

        st.write(
            "Đối chiếu năng lượng liên kết dự đoán của Alkaloid "
            "với chất đối chứng tương ứng trên cùng protein mục tiêu."
        )

        comp_p = st.radio(
            "Protein đối chứng:",
            ["BACE1", "AChE"],
            horizontal=True,
            key="comp_p",
        )

        control_data = controls[comp_p]

        with st.container(border=True):
            selected_comp = st.selectbox(
                "Chọn Alkaloid để so sánh:",
                list(alkaloid_db.keys()),
                index=(
                    list(alkaloid_db.keys()).index(selected)
                    if selected in alkaloid_db
                    else 0
                ),
            )

            user_dg = alkaloid_db[selected_comp][comp_p]["dg"]

            col1, col2 = st.columns(2)

            col1.metric(
                f"Alkaloid: {selected_comp}",
                f"{user_dg:.1f} kcal/mol",
            )

            col2.metric(
                f"Chất đối chứng: {control_data['name']}",
                f"{control_data['dg']:.1f} kcal/mol",
            )

            if user_dg < control_data["dg"]:
                st.success(
                    f"{selected_comp} có giá trị ΔG dự đoán âm hơn "
                    f"{control_data['name']} trong kết quả docking."
                )
            elif user_dg > control_data["dg"]:
                st.warning(
                    f"{selected_comp} có giá trị ΔG dự đoán kém thuận lợi "
                    f"hơn {control_data['name']} trong kết quả docking."
                )
            else:
                st.info(
                    "Hai hợp chất có giá trị ΔG dự đoán bằng nhau."
                )

            st.caption(
                "So sánh này chỉ phản ánh kết quả docking trong điều kiện "
                "mô phỏng, không khẳng định hiệu quả điều trị hoặc "
                "khả năng ức chế enzyme trên thực nghiệm."
            )

        # --- ĐỒ THỊ SO SÁNH ---
        st.markdown("#### 📊 So sánh năng lượng liên kết")

        chart_data = pd.DataFrame({
            "Hợp chất": [
                control_data["name"],
                selected_comp,
            ],
            "Năng lượng liên kết (kcal/mol)": [
                abs(control_data["dg"]),
                abs(user_dg),
            ],
        })

        import plotly.express as px

        fig = px.bar(
            chart_data,
            x="Hợp chất",
            y="Năng lượng liên kết (kcal/mol)",
            text="Năng lượng liên kết (kcal/mol)",
            color="Hợp chất",
            color_discrete_sequence=[
                "#1f77b4",
                "#00A6A6",
            ],
        )

        fig.update_xaxes(
            title_text="",
            tickangle=0,
        )

        fig.update_yaxes(
            title_text="Giá trị tuyệt đối |ΔG| (kcal/mol)"
        )

        fig.update_traces(
            texttemplate="%{text:.1f}",
            textposition="outside",
        )

        fig.update_layout(
            showlegend=False,
            height=380,
            margin=dict(l=20, r=20, t=30, b=20),
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

        st.caption(
            "Biểu đồ thể hiện giá trị tuyệt đối |ΔG| để thuận tiện "
            "quan sát. Giá trị ΔG gốc càng âm thường cho thấy "
            "kết quả docking thuận lợi hơn trong cùng điều kiện mô phỏng."
        )


# --- MODULE 3: PHÂN TÍCH & XUẤT BÁO CÁO ---
if page == "3. Phân tích & Xuất báo cáo":

    st.title("📊 Phân tích kết quả & Xuất báo cáo")

    # =========================================================
    # HÀM HỖ TRỢ
    # =========================================================
    def get_value(row, columns, default=None):
        """Lấy dữ liệu từ cột đầu tiên tồn tại trong DataFrame."""
        for col in columns:
            if col in row.index:
                value = row[col]
                if pd.notna(value):
                    return value
        return default

    def format_value(value, unit=""):
        if value is None:
            return "Chưa có dữ liệu"
        try:
            if pd.isna(value):
                return "Chưa có dữ liệu"
        except (TypeError, ValueError):
            pass
        return f"{value}{unit}"

    def lipinski_check(mw, logp, hbd, hba):
        """Đánh giá theo 4 tiêu chí Lipinski."""
        criteria = []

        if mw is not None:
            criteria.append(mw <= 500)

        if logp is not None:
            criteria.append(logp <= 5)

        if hbd is not None:
            criteria.append(hbd <= 5)

        if hba is not None:
            criteria.append(hba <= 10)

        if not criteria:
            return None, None

        violations = len([x for x in criteria if not x])
        return violations, len(criteria)

    # =========================================================
    # SIDEBAR
    # =========================================================
    with st.sidebar:
        st.header("📋 Hướng dẫn Module 3")
        st.info("""
        **1. Thông tin phân tử:** Tra cứu công thức và các thông số
        hóa lý của hợp chất.

        **2. Kết quả Docking:** Đối chiếu năng lượng liên kết
        dự đoán với chất đối chứng.

        **3. Hồ sơ ADMET:** Quan sát các chỉ số hấp thu,
        phân bố và độc tính dự đoán nếu có dữ liệu.

        **4. Xuất báo cáo:** Tải kết quả phân tích dưới dạng file TXT.
        """)

    # =========================================================
    # CHỌN HỢP CHẤT
    # =========================================================
    if df.empty:
        st.warning("Thư viện Alkaloid hiện chưa có dữ liệu.")
        st.stop()

    if "selected_compound" not in st.session_state:
        st.session_state.selected_compound = df["Name"].iloc[0]

    if st.session_state.selected_compound not in df["Name"].values:
        st.session_state.selected_compound = df["Name"].iloc[0]

    selected_name = st.selectbox(
        "🧪 Chọn hợp chất cần phân tích:",
        df["Name"].tolist(),
        index=df["Name"].tolist().index(
            st.session_state.selected_compound
        ),
        key="module3_compound"
    )

    st.session_state.selected_compound = selected_name

    selected_data = df[
        df["Name"] == selected_name
    ].iloc[0]

    # =========================================================
    # TRÍCH XUẤT THÔNG SỐ
    # =========================================================
    compound_name = selected_data["Name"]
    formula = get_value(selected_data, ["Formula"])

    mw = get_value(selected_data, ["MW"])
    logp = get_value(selected_data, ["LogP"])
    hbd = get_value(selected_data, ["HBD"])
    hba = get_value(selected_data, ["HBA"])

    dg_bace1 = get_value(
        selected_data,
        ["dG_BACE1", "Affinity_BACE1"]
    )

    dg_ache = get_value(
        selected_data,
        ["dG_AChE", "Affinity_AChE"]
    )

    bbb_logbb = get_value(
        selected_data,
        ["BBB_logBB", "LogBB", "BBB_LogBB", "logBB"]
    )

    bbb_prediction = get_value(
        selected_data,
        ["BBB_Permeability"]
    )

    hia = get_value(
        selected_data,
        ["HIA", "Intestinal_Absorption", "Human_Intestinal_Absorption"]
    )

    ames = get_value(
        selected_data,
        ["AMES", "AMES_Toxicity"]
    )

    skin = get_value(
        selected_data,
        ["Skin_Sensitization", "SkinSensitization"]
    )

    hepatotoxicity = get_value(
        selected_data,
        ["Hepatotoxicity", "Liver_Toxicity"]
    )

    # =========================================================
    # ĐÁNH GIÁ LIPINSKI
    # =========================================================
    violations, available_criteria = lipinski_check(
        mw, logp, hbd, hba
    )

    if violations is None:
        lipinski_text = "Chưa đủ dữ liệu để đánh giá"
    elif available_criteria == 4:
        if violations == 0:
            lipinski_text = "Không vi phạm quy tắc Lipinski"
        elif violations <= 1:
            lipinski_text = (
                f"Có {violations} tiêu chí vi phạm"
            )
        else:
            lipinski_text = (
                f"Có {violations} tiêu chí vi phạm"
            )
    else:
        lipinski_text = (
            f"Có {violations} vi phạm trên "
            f"{available_criteria} tiêu chí có dữ liệu"
        )

    # =========================================================
    # THÔNG TIN HỢP CHẤT
    # =========================================================
    st.subheader(f"🧪 Thông tin hợp chất: {compound_name}")

    with st.container(border=True):
        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Công thức hóa học",
            format_value(formula)
        )

        c2.metric(
            "Khối lượng phân tử (MW)",
            format_value(mw, " g/mol")
        )

        c3.metric(
            "Hệ số phân bố (LogP)",
            format_value(logp)
        )

        st.divider()

        c1, c2, c3 = st.columns(3)

        c1.metric("HBD", format_value(hbd))
        c2.metric("HBA", format_value(hba))
        c3.metric("Số vi phạm Lipinski", format_value(violations))

        if violations == 0 and available_criteria == 4:
            st.success(f"**Đánh giá Lipinski:** {lipinski_text}")
        elif violations is not None:
            st.warning(f"**Đánh giá Lipinski:** {lipinski_text}")
        else:
            st.info(f"**Đánh giá Lipinski:** {lipinski_text}")

        st.caption(
            "Quy tắc Lipinski hỗ trợ đánh giá đặc điểm hóa lý "
            "liên quan đến khả năng hấp thu đường uống; "
            "không phải bằng chứng xác nhận hiệu quả hoặc độ an toàn."
        )

    # =========================================================
    # KẾT QUẢ DOCKING VÀ ADMET
    # =========================================================
    col_left, col_right = st.columns([1, 1])

    with col_left:
        with st.container(border=True):
            st.subheader("🎯 Năng lượng liên kết (Affinity)")

            st.metric(
                "BACE1 ΔG",
                format_value(dg_bace1, " kcal/mol")
            )

            st.metric(
                "AChE ΔG",
                format_value(dg_ache, " kcal/mol")
            )

            st.caption(
                "Giá trị ΔG càng âm thường thể hiện kết quả "
                "docking thuận lợi hơn trong cùng điều kiện mô phỏng. "
                "Chỉ số này không trực tiếp chứng minh khả năng ức chế enzyme."
            )

        st.markdown("#### 🧠 Khả năng qua hàng rào máu não (BBB)")

        if bbb_logbb is not None:
            st.metric(
                "Chỉ số log BB",
                format_value(bbb_logbb)
            )
            st.caption(
                "log BB là chỉ số dự đoán phân bố nồng độ giữa não "
                "và máu. Giá trị cần được diễn giải theo mô hình "
                "dự đoán và không thay thế thử nghiệm thực nghiệm."
            )
        elif bbb_prediction is not None:
            st.write(
                f"**Kết quả dự đoán BBB:** {format_value(bbb_prediction)}"
            )
            st.caption(
                "Kết quả phân loại dự đoán, không phải xác nhận "
                "khả năng vượt qua hàng rào máu não trên cơ thể sống."
            )
        else:
            st.info("Chưa có dữ liệu dự đoán BBB.")

    with col_right:
        with st.container(border=True):
            st.subheader("🕸️ Hồ sơ ADMET Radar")

            try:
                st.plotly_chart(
                    create_admet_radar(selected_data),
                    use_container_width=True
                )
                st.caption(
                    "Biểu đồ thể hiện các thông số ADMET có trong "
                    "bộ dữ liệu. Hướng và mức độ tốt/xấu của từng "
                    "chỉ số cần được xem xét theo ý nghĩa riêng."
                )
            except Exception:
                st.info(
                    "Chưa thể tạo biểu đồ ADMET do thiếu dữ liệu "
                    "hoặc thông số đầu vào."
                )

    # =========================================================
    # BẢNG ADMET
    # =========================================================
    st.markdown("---")
    st.subheader("🧬 Các thông số ADMET dự đoán")

    admet_rows = [
        ("Hấp thu qua ruột (HIA)", hia),
        ("Khả năng qua hàng rào máu não (log BB)", bbb_logbb),
        ("Độc tính AMES", ames),
        ("Mẫn cảm da", skin),
        ("Độc tính gan", hepatotoxicity),
    ]

    admet_table = pd.DataFrame(
        [
            {
                "Thông số": label,
                "Giá trị dự đoán": format_value(value)
            }
            for label, value in admet_rows
            if value is not None
        ]
    )

    if not admet_table.empty:
        st.dataframe(
            admet_table,
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info(
            "Bộ dữ liệu hiện chưa có các thông số ADMET bổ sung "
            "để hiển thị."
        )

    st.caption(
        "Các thông số ADMET là kết quả dự đoán từ mô hình, "
        "không phải kết quả thử nghiệm độc tính hoặc dược động học."
    )

    # =========================================================
    # XUẤT BÁO CÁO
    # =========================================================
    st.markdown("---")
    st.header("📄 Xuất báo cáo phân tích")

    current_time = time.strftime("%d/%m/%Y %H:%M:%S")

    report_text = f"""
======================================================================
              PHYTOINSIGHT PLATFORM
              BÁO CÁO PHÂN TÍCH HỢP CHẤT
======================================================================

Dự án: Nghiên cứu In Silico tương tác Alkaloid cây sen
hướng đích AChE và BACE1 liên quan đến bệnh Alzheimer.

Tác giả: Quách Gia An
Đơn vị: Trường THPT Chuyên Hùng Vương
Thời gian trích xuất: {current_time}

----------------------------------------------------------------------
I. THÔNG TIN HỢP CHẤT
----------------------------------------------------------------------

Tên hợp chất: {compound_name}
Công thức hóa học: {format_value(formula)}

----------------------------------------------------------------------
II. THÔNG SỐ HÓA LÝ
----------------------------------------------------------------------

Khối lượng phân tử (MW): {format_value(mw, " g/mol")}
Hệ số phân bố (LogP): {format_value(logp)}
Liên kết Hydrogen Donor (HBD): {format_value(hbd)}
Liên kết Hydrogen Acceptor (HBA): {format_value(hba)}

Đánh giá Lipinski: {lipinski_text}

Lưu ý: Đánh giá Lipinski dựa trên các thông số hóa lý có sẵn.
Việc tuân thủ quy tắc này không đồng nghĩa với việc hợp chất
chắc chắn có khả năng hấp thu tốt hoặc có hiệu quả điều trị.

----------------------------------------------------------------------
III. KẾT QUẢ MÔ PHỎNG DOCKING
----------------------------------------------------------------------

Protein BACE1:
Năng lượng liên kết dự đoán: {format_value(dg_bace1, " kcal/mol")}
Chất đối chứng Verubecestat: -8.5 kcal/mol

Protein AChE:
Năng lượng liên kết dự đoán: {format_value(dg_ache, " kcal/mol")}
Chất đối chứng Donepezil: -7.9 kcal/mol

Lưu ý: Giá trị Affinity là kết quả dự đoán từ mô phỏng docking.
Giá trị càng âm thường thể hiện kết quả docking thuận lợi hơn
trong cùng điều kiện mô phỏng. Không thể dùng riêng chỉ số này
để khẳng định khả năng ức chế enzyme trên thực nghiệm.

----------------------------------------------------------------------
IV. CÁC THÔNG SỐ ADMET DỰ ĐOÁN
----------------------------------------------------------------------

Hấp thu qua ruột (HIA): {format_value(hia)}
Khả năng qua hàng rào máu não (BBB/log BB):
{format_value(bbb_logbb if bbb_logbb is not None else bbb_prediction)}

Độc tính AMES: {format_value(ames)}
Mẫn cảm da: {format_value(skin)}
Độc tính gan: {format_value(hepatotoxicity)}

Lưu ý: Đây là các kết quả dự đoán từ mô hình. Chúng cần được
kiểm chứng bằng các phương pháp thực nghiệm phù hợp.

----------------------------------------------------------------------
V. KẾT LUẬN
----------------------------------------------------------------------

Kết quả phân tích cung cấp thông tin ban đầu về đặc điểm hóa lý,
năng lượng liên kết dự đoán và các thông số ADMET của hợp chất
{compound_name}.

Các kết quả In Silico có ý nghĩa định hướng cho việc lựa chọn
hợp chất và thiết kế nghiên cứu tiếp theo. Chưa thể kết luận
hợp chất có hiệu quả điều trị Alzheimer nếu chưa có các nghiên
cứu kiểm chứng bằng thực nghiệm.

======================================================================
              PHYTOINSIGHT PLATFORM
======================================================================
"""

    st.download_button(
        label="📥 TẢI BÁO CÁO PHÂN TÍCH (.TXT)",
        data=report_text,
        file_name=f"PhytoInsight_Report_{compound_name}.txt",
        mime="text/plain",
        use_container_width=True
    )

# --- MODULE 4: TƯƠNG ĐỒNG CẤU TRÚC PHÂN TỬ BẰNG TANIMOTO CHUẨN ---
elif page in ["4. Phân tích cấu trúc", "4. Phân tích Cấu trúc & Tương đồng Đa thông số (Tanimoto Liên tục)"] or "4. Phân tích" in page:
    import pandas as pd
    import plotly.express as px
    import streamlit as st

    try:
        from rdkit import Chem, DataStructs
        from rdkit.Chem import Crippen, Descriptors, Lipinski, rdFingerprintGenerator, rdMolDescriptors
    except ImportError:
        st.error(
            "Module 4 cần RDKit để đọc SMILES, tạo Morgan fingerprint và tính Tanimoto. "
            "Hãy thêm `rdkit>=2024.3.1` vào requirements.txt rồi triển khai lại ứng dụng."
        )
        st.code("rdkit>=2024.3.1", language="text")
        st.stop()

    st.title("🧬 Module 4: Phân tích tương đồng cấu trúc – Tanimoto chuẩn")
    st.markdown(
        "Nhập trực tiếp cấu trúc phân tử bằng **SMILES**. Bảy alkaloid cây sen được nạp sẵn; "
        "người dùng có thể thêm nhiều hợp chất khác bằng các ô nhập bên dưới. "
        "Hệ số Tanimoto được tính từ Morgan fingerprint, không tính từ MW/LogP/điểm docking."
    )

    with st.sidebar:
        st.markdown("---")
        st.markdown("### 📖 Hướng dẫn Module 4")
        st.info(
            "1. Bảy alkaloid mẫu đã có sẵn trong hệ thống.\n"
            "2. Chọn số hợp chất mới muốn thêm, nhập tên và SMILES vào từng ô.\n"
            "3. Nhấn **Thêm hợp chất vào thư viện**.\n"
            "4. Hệ thống kiểm tra SMILES, tạo Morgan fingerprint và tính Tanimoto.\n"
            "5. Xem bảng so sánh với Donepezil/Verubecestat và ma trận tương đồng.\n\n"
            "Tanimoto phản ánh độ giống cấu trúc theo fingerprint đã chọn; không chứng minh "
            "hoạt tính ức chế hay hiệu quả điều trị."
        )

    st.subheader("1. Phương pháp tính")
    st.latex(r"T(A,B)=\frac{|A\cap B|}{|A\cup B|}=\frac{c}{a+b-c}")
    st.caption(
        "Morgan fingerprint: radius = 2 (ECFP4-like), 2048 bit, có xét thông tin lập thể. "
        "a và b là số bit bật của từng fingerprint; c là số bit bật chung."
    )

    # SMILES isomeric cho 7 alkaloid mẫu; Nornuciferine là O-nornuciferine (CID 197017)
    # theo cấu trúc nhóm đã lựa chọn, không phải N-Nornuciferine.
    default_compounds = [
        {"Hợp chất": "Nuciferine", "PubChem CID": "10146", "SMILES": "CN1CCC2=CC(=C(C3=C2[C@H]1CC4=CC=CC=C43)OC)OC"},
        {"Hợp chất": "Nornuciferine", "PubChem CID": "197017", "SMILES": "CN1CCC2=CC(=C(C3=C2[C@H]1CC4=CC=CC=C43)OC)O"},
        {"Hợp chất": "Pronuciferine", "PubChem CID": "200480", "SMILES": "CN1CCC2=CC(=C(C3=C2[C@H]1CC34C=CC(=O)C=C4)OC)OC"},
        {"Hợp chất": "Roemerine", "PubChem CID": "119204", "SMILES": "CN1CCC2=CC3=C(C4=C2[C@H]1CC5=CC=CC=C54)OCO3"},
        {"Hợp chất": "Neferine", "PubChem CID": "159654", "SMILES": "CN1CCC2=CC(=C(C=C2[C@H]1CC3=CC=C(C=C3)OC)OC4=C(C=CC(=C4)C[C@@H]5C6=CC(=C(C=C6CCN5C)OC)OC)O)OC"},
        {"Hợp chất": "Liensinine", "PubChem CID": "160644", "SMILES": "CN1CCC2=CC(=C(C=C2[C@H]1CC3=CC=C(C=C3)O)OC4=C(C=CC(=C4)C[C@@H]5C6=CC(=C(C=C6CCN5C)OC)OC)O)OC"},
        {"Hợp chất": "Isoliensinine", "PubChem CID": "5274591", "SMILES": "CN1CCC2=CC(=C(C=C2[C@H]1CC3=CC=C(C=C3)OC)OC4=C(C=CC(=C4)C[C@@H]5C6=CC(=C(C=C6CCN5C)OC)O)O)OC"},
    ]

    st.subheader("2. Thư viện alkaloid mẫu")
    st.dataframe(
        pd.DataFrame(default_compounds)[["Hợp chất", "PubChem CID"]],
        use_container_width=True,
        hide_index=True,
    )
    with st.expander("Xem SMILES của 7 alkaloid mẫu", expanded=False):
        for item in default_compounds:
            st.text_input(
                f"{item['Hợp chất']} – SMILES",
                value=item["SMILES"],
                key=f"m4_default_smiles_view_{item['PubChem CID']}",
                disabled=True,
            )

    st.subheader("3. Nhập trực tiếp hợp chất mở rộng")
    st.caption(
        "Không cần tải tệp. Mỗi hợp chất cần có tên và chuỗi SMILES hợp lệ. "
        "Có thể thêm nhiều đợt; danh sách đã thêm được giữ trong phiên làm việc hiện tại."
    )
    n_new = st.number_input(
        "Số hợp chất mới muốn nhập trong lần này:",
        min_value=1, max_value=20, value=1, step=1,
        key="m4_number_new_compounds_direct_v5",
    )
    new_rows = []
    with st.form(key=f"m4_direct_compound_form_v5_{int(n_new)}", clear_on_submit=False):
        for idx in range(int(n_new)):
            st.markdown(f"**Hợp chất mới #{idx + 1}**")
            name_col, cid_col = st.columns([2, 1])
            new_name = name_col.text_input(
                "Tên hợp chất", key=f"m4_new_name_v5_{idx}",
                placeholder="Ví dụ: Hợp chất X"
            )
            new_cid = cid_col.text_input(
                "PubChem CID (không bắt buộc)", key=f"m4_new_cid_v5_{idx}",
                placeholder="Có thể để trống"
            )
            new_smiles = st.text_area(
                "SMILES của hợp chất", key=f"m4_new_smiles_v5_{idx}",
                height=75, placeholder="Dán chuỗi SMILES vào đây"
            )
            new_rows.append({"Hợp chất": new_name, "PubChem CID": new_cid, "SMILES": new_smiles})
            if idx < int(n_new) - 1:
                st.divider()
        add_submitted = st.form_submit_button("➕ Thêm hợp chất vào thư viện", use_container_width=True)

    if "m4_custom_compounds_direct_v5" not in st.session_state:
        st.session_state["m4_custom_compounds_direct_v5"] = []

    if add_submitted:
        accepted = []
        errors = []
        for idx, row in enumerate(new_rows, start=1):
            name = str(row["Hợp chất"] or "").strip()
            smiles = str(row["SMILES"] or "").strip()
            cid = str(row["PubChem CID"] or "").strip()
            if not name and not smiles:
                continue
            if not name or not smiles:
                errors.append(f"Dòng {idx}: cần nhập cả tên và SMILES.")
                continue
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                errors.append(f"{name}: SMILES không hợp lệ, vui lòng kiểm tra lại.")
                continue
            accepted.append({
                "Hợp chất": name,
                "PubChem CID": cid,
                "SMILES": Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True),
            })
        if errors:
            for err in errors:
                st.error(err)
        if accepted:
            existing = st.session_state["m4_custom_compounds_direct_v5"]
            for item in accepted:
                # Nếu trùng tên, thay cấu trúc cũ bằng cấu trúc vừa nhập.
                existing = [x for x in existing if x["Hợp chất"].casefold() != item["Hợp chất"].casefold()]
                existing.append(item)
            st.session_state["m4_custom_compounds_direct_v5"] = existing
            st.success(f"Đã thêm/cập nhật {len(accepted)} hợp chất hợp lệ.")

    custom_compounds = st.session_state.get("m4_custom_compounds_direct_v5", [])
    if custom_compounds:
        with st.expander(f"Danh sách hợp chất tự nhập ({len(custom_compounds)})", expanded=True):
            st.dataframe(
                pd.DataFrame(custom_compounds)[["Hợp chất", "PubChem CID", "SMILES"]],
                use_container_width=True,
                hide_index=True,
            )
            remove_names = st.multiselect(
                "Chọn hợp chất tự nhập muốn xóa:",
                options=[x["Hợp chất"] for x in custom_compounds],
                key="m4_remove_custom_compounds_v5",
            )
            if st.button("🗑️ Xóa hợp chất đã chọn", key="m4_remove_custom_btn_v5"):
                st.session_state["m4_custom_compounds_direct_v5"] = [
                    x for x in custom_compounds if x["Hợp chất"] not in remove_names
                ]
                st.rerun()

    st.session_state["m4_compounds_catalog"] = default_compounds + custom_compounds

    # Hai cấu trúc thuốc đối chứng được khai báo riêng, có thể chỉnh trực tiếp.
    with st.expander("⚗️ Cấu trúc thuốc đối chứng", expanded=False):
        donepezil_smiles = st.text_area(
            "Donepezil – PubChem CID 3152",
            value="COC1=C(C=C2C(=C1)CC(C2=O)CC3CCN(CC3)CC4=CC=CC=C4)OC",
            key="m4_donepezil_smiles_direct_v5", height=65,
        )
        verubecestat_smiles = st.text_area(
            "Verubecestat – PubChem CID 51352361",
            value="C[C@]1(CS(=O)(=O)N(C(=N1)N)C)C2=C(C=CC(=C2)NC(=O)C3=NC=C(C=C3)F)F",
            key="m4_verubecestat_smiles_direct_v5", height=65,
        )

    fp_generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=2048, includeChirality=True
    )

    def _m4_parse_smiles(smiles_value):
        if not isinstance(smiles_value, str) or not smiles_value.strip():
            return None
        try:
            return Chem.MolFromSmiles(smiles_value.strip())
        except Exception:
            return None

    reference_mols = {}
    for ref_name, ref_smiles in {
        "Donepezil": donepezil_smiles,
        "Verubecestat": verubecestat_smiles,
    }.items():
        ref_mol = _m4_parse_smiles(ref_smiles)
        if ref_mol is not None:
            reference_mols[ref_name] = ref_mol
        else:
            st.error(f"SMILES của thuốc đối chứng {ref_name} không hợp lệ.")

    sample_records = []
    invalid_records = []
    for row in default_compounds + custom_compounds:
        name = str(row.get("Hợp chất", "")).strip()
        smiles = str(row.get("SMILES", "")).strip()
        mol = _m4_parse_smiles(smiles)
        if not name or mol is None:
            invalid_records.append(name or "Dòng không tên")
            continue
        sample_records.append({
            "Hợp chất": name,
            "PubChem CID": str(row.get("PubChem CID", "")),
            "SMILES": Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True),
            "Mol": mol,
        })

    if invalid_records:
        st.warning("Bỏ qua cấu trúc không hợp lệ: " + ", ".join(invalid_records))

    if len(reference_mols) == 2 and sample_records:
        ref_names = ["Donepezil", "Verubecestat"]
        all_names = ref_names + [r["Hợp chất"] for r in sample_records]
        all_mols = [reference_mols[n] for n in ref_names] + [r["Mol"] for r in sample_records]
        fingerprints = [fp_generator.GetFingerprint(mol) for mol in all_mols]

        donepezil_scores = DataStructs.BulkTanimotoSimilarity(fingerprints[0], fingerprints[2:])
        verubecestat_scores = DataStructs.BulkTanimotoSimilarity(fingerprints[1], fingerprints[2:])
        comparison_df = pd.DataFrame({
            "Hợp chất": [r["Hợp chất"] for r in sample_records],
            "Tanimoto / Donepezil": donepezil_scores,
            "Tanimoto / Verubecestat": verubecestat_scores,
        })

        descriptor_rows = []
        for record in sample_records:
            mol = record["Mol"]
            descriptor_rows.append({
                "Hợp chất": record["Hợp chất"],
                "MW (g/mol)": Descriptors.MolWt(mol),
                "cLogP": Crippen.MolLogP(mol),
                "TPSA (Å²)": rdMolDescriptors.CalcTPSA(mol),
                "HBD": Lipinski.NumHDonors(mol),
                "HBA": Lipinski.NumHAcceptors(mol),
                "Số vòng": rdMolDescriptors.CalcNumRings(mol),
            })
        descriptor_df = pd.DataFrame(descriptor_rows)

        st.markdown("---")
        st.subheader("4. Kết quả Tanimoto cấu trúc")
        st.dataframe(
            comparison_df.style.format({
                "Tanimoto / Donepezil": "{:.3f}",
                "Tanimoto / Verubecestat": "{:.3f}",
            }),
            use_container_width=True, hide_index=True,
        )

        melted = comparison_df.melt(
            id_vars=["Hợp chất"],
            value_vars=["Tanimoto / Donepezil", "Tanimoto / Verubecestat"],
            var_name="Thuốc đối chứng", value_name="Tanimoto",
        )
        fig_bar = px.bar(
            melted, x="Hợp chất", y="Tanimoto", color="Thuốc đối chứng",
            barmode="group", range_y=[0, 1],
            title="Độ tương đồng cấu trúc so với thuốc đối chứng",
        )
        st.plotly_chart(fig_bar, use_container_width=True)

        st.subheader("5. Ma trận tương đồng toàn thư viện")
        matrix_limit = 120
        matrix_n = min(len(fingerprints), matrix_limit)
        matrix_fps = fingerprints[:matrix_n]
        matrix_names = all_names[:matrix_n]
        matrix = [
            [float(v) for v in DataStructs.BulkTanimotoSimilarity(fp, matrix_fps)]
            for fp in matrix_fps
        ]
        matrix_df = pd.DataFrame(matrix, index=matrix_names, columns=matrix_names)
        fig_heat = px.imshow(
            matrix_df, text_auto=".2f", aspect="auto", zmin=0, zmax=1,
            color_continuous_scale="Blues",
            labels={"x": "Hợp chất", "y": "Hợp chất", "color": "Tanimoto"},
        )
        fig_heat.update_xaxes(side="top")
        st.plotly_chart(fig_heat, use_container_width=True)
        if len(fingerprints) > matrix_limit:
            st.caption(f"Ma trận hiển thị {matrix_limit} cấu trúc đầu tiên để bảo đảm tốc độ; bảng so sánh vẫn chứa toàn bộ {len(sample_records)} hợp chất.")

        st.subheader("6. Descriptor hóa lý tính từ SMILES")
        st.dataframe(
            descriptor_df.style.format({
                "MW (g/mol)": "{:.2f}", "cLogP": "{:.2f}",
                "TPSA (Å²)": "{:.2f}",
            }),
            use_container_width=True, hide_index=True,
        )
        st.info(
            "Diễn giải: Tanimoto cao hơn biểu thị fingerprint có nhiều bit cấu trúc chung hơn "
            "theo Morgan radius 2/2048 bit. Chỉ số này không đồng nghĩa với tương đồng hoạt tính, "
            "ái lực docking, cơ chế tác dụng hoặc hiệu quả điều trị."
        )
    else:
        st.warning("Cần có cấu trúc SMILES hợp lệ cho cả hai thuốc đối chứng và ít nhất một hợp chất để tính Tanimoto.")

# --- MODULE 5: TỐI ƯU HỆ DUNG MÔI THEO KHÔNG GIAN HANSEN ---
elif page in ["5. Tối ưu dung môi", "5. Tối ưu Dung môi"]:
    import numpy as np
    import pandas as pd
    import plotly.express as px
    import plotly.graph_objects as go
    import streamlit as st
    from scipy.optimize import minimize as scipy_minimize

    try:
        st.title("🧪 Module 5: Tối ưu hệ dung môi theo Hansen (HSP)")

        st.warning(
            "**PHẠM VI ĐÁNH GIÁ: MÔ PHỎNG TÍNH TOÁN LÝ THUYẾT – KHÔNG PHẢI KẾT QUẢ THỰC NGHIỆM.**\n\n"
            "Module sử dụng thông số HSP đầu vào và giả định phối trộn tuyến tính để ước lượng "
            "độ tương thích giữa chất mục tiêu và hỗn hợp dung môi. Kết quả không trực tiếp xác định "
            "độ tan thực tế, hiệu suất chiết hoặc lượng alkaloid thu hồi."
        )

        with st.sidebar:
            st.markdown("---")
            st.markdown("### 📖 Hướng dẫn Module 5")
            st.info(
                "1. Chọn hoặc nhập tên hợp chất mục tiêu.\n"
                "2. Nhập ba thông số HSP: δD, δP và δH.\n"
                "3. Chỉ nhập R₀ khi có nguồn dữ liệu phù hợp.\n"
                "4. Chọn các dung môi và xác định tỷ lệ bằng SLSQP hoặc nhập thủ công.\n"
                "5. Đọc Ra, RED và biểu đồ để đánh giá độ tương thích theo mô hình."
            )

        st.markdown(
            "Module 5 sử dụng **Hansen Solubility Parameters (HSP)** để so sánh "
            "thông số hòa tan của chất mục tiêu với thông số ước tính của hỗn hợp dung môi. "
            "Thuật toán SLSQP tìm tỷ lệ phối trộn làm giảm khoảng cách Hansen trong phạm vi "
            "các dung môi được lựa chọn."
        )

        with st.expander("📖 Cơ sở toán học và giả định mô hình", expanded=False):
            st.markdown("**1. Khoảng cách Hansen:**")
            st.latex(
                r"R_a=\sqrt{4(\delta_{D,mix}-\delta_{D,t})^2+"
                r"(\delta_{P,mix}-\delta_{P,t})^2+"
                r"(\delta_{H,mix}-\delta_{H,t})^2}"
            )

            st.markdown("**2. Chỉ số RED:**")
            st.latex(r"RED=\frac{R_a}{R_0}")
            st.caption(
                "Chỉ tính RED khi có R₀ phù hợp. RED < 1 gợi ý điểm HSP nằm trong "
                "cầu Hansen theo R₀ đã nhập; không chứng minh chất tan hoàn toàn."
            )

            st.markdown("**3. Ước lượng HSP hỗn hợp:**")
            st.latex(
                r"\delta_{j,mix}\approx\sum_i\phi_i\delta_{j,i},"
                r"\quad \sum_i\phi_i=1"
            )
            st.caption(
                "φᵢ là phần thể tích của dung môi thứ i. Mô hình giả định phép phối trộn "
                "gần lý tưởng và chưa mô tả đầy đủ tương tác không lý tưởng, nhiệt độ, "
                "độ nhớt, khuếch tán hoặc nền nguyên liệu."
            )

        # ---------------------------------------------------------
        # 1. THƯ VIỆN DUNG MÔI
        # ---------------------------------------------------------
        solvent_defaults = pd.DataFrame([
            {"Dung môi": "Nước (Water)", "δD": 15.5, "δP": 16.0, "δH": 42.3},
            {"Dung môi": "Ethanol", "δD": 15.8, "δP": 8.8, "δH": 19.4},
            {"Dung môi": "Methanol", "δD": 15.1, "δP": 12.3, "δH": 22.3},
            {"Dung môi": "Acetone", "δD": 15.5, "δP": 10.4, "δH": 7.0},
            {"Dung môi": "Ethyl Acetate", "δD": 15.8, "δP": 5.3, "δH": 7.2},
            {"Dung môi": "Chloroform", "δD": 17.8, "δP": 3.1, "δH": 5.7},
            {"Dung môi": "Dichloromethane", "δD": 17.0, "δP": 7.3, "δH": 7.1},
            {"Dung môi": "Hexane", "δD": 14.9, "δP": 0.0, "δH": 0.0},
            {"Dung môi": "Isopropanol", "δD": 15.8, "δP": 6.1, "δH": 16.4},
        ])

        st.subheader("1. Nhập thông số HSP của chất mục tiêu")

        catalog = st.session_state.get("m4_compounds_catalog", [])
        catalog_names = [
            str(item.get("Hợp chất", "")).strip()
            for item in catalog
            if isinstance(item, dict) and str(item.get("Hợp chất", "")).strip()
        ]
        name_options = list(dict.fromkeys(catalog_names))
        current_selected = st.session_state.get("selected_compound", "")

        choose_existing = st.checkbox(
            "Chọn tên từ thư viện Module 4",
            value=bool(name_options),
            key="m5_use_m4_name_v5"
        )

        if choose_existing and name_options:
            default_idx = (
                name_options.index(current_selected)
                if current_selected in name_options else 0
            )
            target_name = st.selectbox(
                "Tên hợp chất mục tiêu",
                name_options,
                index=default_idx,
                key="m5_target_name_catalog_v5"
            )
        else:
            target_name = st.text_input(
                "Nhập tên hợp chất mục tiêu",
                value=current_selected or "",
                key="m5_target_name_custom_v5"
            )

        st.caption(
            "Lưu ý: Việc chọn tên từ thư viện Module 4 chỉ hỗ trợ thống nhất tên hợp chất; "
            "không tự động xác định thông số HSP của hợp chất."
        )

        c1, c2, c3, c4 = st.columns(4)
        target_dD = c1.number_input(
            "δD (MPa½)", min_value=0.0, value=0.0, step=0.1,
            key="m5_target_dD_direct_v5"
        )
        target_dP = c2.number_input(
            "δP (MPa½)", min_value=0.0, value=0.0, step=0.1,
            key="m5_target_dP_direct_v5"
        )
        target_dH = c3.number_input(
            "δH (MPa½)", min_value=0.0, value=0.0, step=0.1,
            key="m5_target_dH_direct_v5"
        )
        r0_text = c4.text_input(
            "R₀ (MPa½, tùy chọn)",
            value="",
            key="m5_target_r0_direct_v5",
            placeholder="Để trống nếu chưa có"
        )

        target_vec = np.array([target_dD, target_dP, target_dH], dtype=float)
        target_valid = (
            bool(str(target_name).strip())
            and np.all(np.isfinite(target_vec))
            and np.any(target_vec > 0)
        )

        r0_value = None
        r0_error = None

        if str(r0_text).strip():
            try:
                candidate_r0 = float(str(r0_text).strip().replace(",", "."))
                if np.isfinite(candidate_r0) and candidate_r0 > 0:
                    r0_value = candidate_r0
                else:
                    r0_error = "R₀ phải là số lớn hơn 0."
            except ValueError:
                r0_error = "R₀ phải được nhập dưới dạng số hợp lệ."

        if r0_error:
            st.error(r0_error)

        if not target_valid:
            st.warning(
                "Hãy nhập tên hợp chất và bộ thông số δD, δP, δH hợp lệ. "
                "Ba thông số không được đồng thời bằng 0."
            )

        # ---------------------------------------------------------
        # 2. CHỈNH SỬA THƯ VIỆN DUNG MÔI
        # ---------------------------------------------------------
        st.subheader("2. Thư viện dung môi")

        st.caption(
            "Các thông số ban đầu là giá trị tham khảo được điền sẵn trong chương trình. "
            "Có thể chỉnh sửa hoặc bổ sung dữ liệu; cần kiểm tra nguồn và điều kiện đo "
            "trước khi sử dụng trong nghiên cứu."
        )

        solvent_df = st.data_editor(
            solvent_defaults,
            key="m5_solvent_editor_direct_v5",
            num_rows="dynamic",
            use_container_width=True,
            hide_index=True,
            column_config={
                "Dung môi": st.column_config.TextColumn("Dung môi", required=True),
                "δD": st.column_config.NumberColumn(
                    "δD (MPa½)", min_value=0.0, format="%.2f"
                ),
                "δP": st.column_config.NumberColumn(
                    "δP (MPa½)", min_value=0.0, format="%.2f"
                ),
                "δH": st.column_config.NumberColumn(
                    "δH (MPa½)", min_value=0.0, format="%.2f"
                ),
            },
        )

        solvent_df = solvent_df.copy()
        solvent_df["Dung môi"] = (
            solvent_df["Dung môi"].fillna("").astype(str).str.strip()
        )

        for col in ["δD", "δP", "δH"]:
            solvent_df[col] = pd.to_numeric(
                solvent_df[col], errors="coerce"
            )

        valid_rows = (
            (solvent_df["Dung môi"] != "")
            & solvent_df[["δD", "δP", "δH"]].notna().all(axis=1)
            & (solvent_df[["δD", "δP", "δH"]] >= 0).all(axis=1)
        )

        solvent_df = (
            solvent_df.loc[valid_rows]
            .drop_duplicates(subset=["Dung môi"], keep="last")
            .reset_index(drop=True)
        )

        # ---------------------------------------------------------
        # 3. CHỌN DUNG MÔI VÀ TÍNH TỶ LỆ
        # ---------------------------------------------------------
        st.subheader("3. Chọn dung môi và xác định tỷ lệ phối trộn")

        if solvent_df.empty:
            st.error(
                "Chưa có dung môi hợp lệ. Hãy nhập ít nhất một dung môi "
                "với đầy đủ ba thông số HSP."
            )

        elif target_valid and not r0_error:
            available_solvents = solvent_df["Dung môi"].tolist()

            default_selected = [
                s for s in ["Ethanol", "Nước (Water)"]
                if s in available_solvents
            ]

            selected_solvents = st.multiselect(
                "Chọn dung môi thành phần",
                available_solvents,
                default=default_selected,
                key="m5_selected_solvents_direct_v5"
            )

            if not selected_solvents:
                st.warning("Hãy chọn ít nhất một dung môi.")

            else:
                selected_df = (
                    solvent_df.set_index("Dung môi")
                    .loc[selected_solvents]
                    .reset_index()
                )

                solvent_matrix = selected_df[
                    ["δD", "δP", "δH"]
                ].to_numpy(dtype=float)

                ratio_mode = st.radio(
                    "Cách xác định tỷ lệ",
                    ["Tự động tối ưu (SLSQP)", "Nhập tỷ lệ thủ công"],
                    horizontal=True,
                    key="m5_ratio_mode_direct_v5"
                )

                weights_array = None
                optimization_ok = False
                optimization_message = ""

                def calculate_ra_squared(weights):
                    """Bình phương khoảng cách Hansen của hỗn hợp."""
                    mix = np.dot(weights, solvent_matrix)
                    delta = mix - target_vec
                    return float(
                        4.0 * delta[0] ** 2
                        + delta[1] ** 2
                        + delta[2] ** 2
                    )

                if ratio_mode == "Tự động tối ưu (SLSQP)":
                    st.caption(
                        "SLSQP tìm tỷ lệ phần thể tích không âm, tổng bằng 100%, "
                        "nhằm giảm khoảng cách Hansen Ra."
                    )

                    n_solvents = len(selected_solvents)

                    if n_solvents == 1:
                        weights_array = np.array([1.0])
                        optimization_ok = True
                        optimization_message = (
                            "Chỉ có một dung môi được chọn; tỷ lệ là 100%."
                        )

                    else:
                        starts = [
                            np.full(n_solvents, 1.0 / n_solvents)
                        ] + [
                            np.eye(n_solvents)[i]
                            for i in range(n_solvents)
                        ]

                        solutions = []

                        for initial in starts:
                            result = scipy_minimize(
                                calculate_ra_squared,
                                x0=initial,
                                method="SLSQP",
                                bounds=[(0.0, 1.0)] * n_solvents,
                                constraints=[
                                    {
                                        "type": "eq",
                                        "fun": lambda w: float(np.sum(w) - 1.0)
                                    }
                                ],
                                options={
                                    "maxiter": 1000,
                                    "ftol": 1e-12,
                                    "disp": False
                                }
                            )

                            if (
                                result.success
                                and np.all(np.isfinite(result.x))
                                and np.sum(result.x) > 0
                            ):
                                candidate = np.clip(result.x, 0.0, 1.0)
                                candidate = candidate / candidate.sum()
                                solutions.append(
                                    (calculate_ra_squared(candidate), candidate)
                                )

                        if solutions:
                            solutions.sort(key=lambda item: item[0])
                            weights_array = solutions[0][1]
                            optimization_ok = True
                            optimization_message = (
                                "Đã tìm được tỷ lệ phối trộn có khoảng cách "
                                "Hansen nhỏ trong phạm vi các dung môi đã chọn."
                            )
                        else:
                            optimization_message = (
                                "SLSQP chưa tìm được nghiệm phù hợp. "
                                "Hãy thử tập dung môi khác hoặc nhập tỷ lệ thủ công."
                            )

                else:
                    raw_percentages = []

                    n_solvents = len(selected_solvents)
                    default_pct = 100 // n_solvents

                    for idx, solvent_name in enumerate(selected_solvents):
                        default_value = (
                            default_pct
                            if idx < n_solvents - 1
                            else 100 - default_pct * (n_solvents - 1)
                        )

                        raw_percentages.append(
                            st.slider(
                                f"Tỷ lệ thể tích {solvent_name} (%)",
                                0, 100, default_value,
                                key=f"m5_manual_ratio_direct_v5_{idx}_{solvent_name}"
                            )
                        )

                    total_pct = float(sum(raw_percentages))

                    if total_pct > 0:
                        weights_array = (
                            np.array(raw_percentages, dtype=float) / total_pct
                        )
                        optimization_ok = True

                        if not np.isclose(total_pct, 100.0):
                            optimization_message = (
                                f"Tổng tỷ lệ nhập là {total_pct:.1f}%. "
                                "Chương trình đã chuẩn hóa các tỷ lệ về tổng 100% "
                                "để thực hiện phép tính."
                            )
                        else:
                            optimization_message = (
                                "Đã sử dụng tỷ lệ thủ công với tổng bằng 100%."
                            )
                    else:
                        optimization_message = (
                            "Tổng tỷ lệ phải lớn hơn 0%."
                        )

                # -------------------------------------------------
                # 4. TÍNH TOÁN VÀ HIỂN THỊ KẾT QUẢ
                # -------------------------------------------------
                if optimization_ok and weights_array is not None:
                    mix_hsp = np.dot(weights_array, solvent_matrix)
                    diff_hsp = mix_hsp - target_vec

                    ra_value = float(
                        np.sqrt(
                            4.0 * diff_hsp[0] ** 2
                            + diff_hsp[1] ** 2
                            + diff_hsp[2] ** 2
                        )
                    )

                    red_value = (
                        ra_value / r0_value
                        if r0_value is not None else None
                    )

                    st.success(optimization_message)

                    st.subheader(f"4. Kết quả phối trộn cho {target_name}")

                    m1, m2, m3 = st.columns(3)
                    m1.metric(
                        "Khoảng cách Hansen Ra",
                        f"{ra_value:.3f} MPa½"
                    )
                    m2.metric(
                        "Chỉ số RED",
                        f"{red_value:.3f}"
                        if red_value is not None
                        else "Chưa nhập R₀"
                    )
                    m3.metric(
                        "Số dung môi thành phần",
                        str(len(selected_solvents))
                    )

                    ratio_df = pd.DataFrame({
                        "Dung môi": selected_solvents,
                        "Tỷ lệ thể tích (%)": weights_array * 100.0,
                        "δD": solvent_matrix[:, 0],
                        "δP": solvent_matrix[:, 1],
                        "δH": solvent_matrix[:, 2],
                    })

                    st.markdown("**Tỷ lệ phối trộn tính toán**")
                    st.dataframe(
                        ratio_df.style.format({
                            "Tỷ lệ thể tích (%)": "{:.2f}",
                            "δD": "{:.2f}",
                            "δP": "{:.2f}",
                            "δH": "{:.2f}",
                        }),
                        use_container_width=True,
                        hide_index=True
                    )

                    st.write(
                        f"**HSP hỗn hợp ước tính:** "
                        f"δD = {mix_hsp[0]:.2f}; "
                        f"δP = {mix_hsp[1]:.2f}; "
                        f"δH = {mix_hsp[2]:.2f} MPa½."
                    )

                    # ---------------------------------------------
                    # 5. PHÂN TÍCH ĐÓNG GÓP CỦA CÁC THÀNH PHẦN HSP
                    # ---------------------------------------------
                    contribution = np.array([
                        4.0 * diff_hsp[0] ** 2,
                        diff_hsp[1] ** 2,
                        diff_hsp[2] ** 2
                    ])

                    contribution_sum = float(contribution.sum())

                    contribution_pct = (
                        contribution / contribution_sum * 100.0
                        if contribution_sum > 0
                        else np.zeros(3)
                    )

                    contribution_labels = [
                        "δD – Thành phần phân tán",
                        "δP – Thành phần phân cực",
                        "δH – Thành phần liên kết hydro"
                    ]

                    dominant_idx = int(np.argmax(contribution))
                    dominant_label = contribution_labels[dominant_idx]
                    dominant_pct = float(contribution_pct[dominant_idx])

                    # So sánh với dung môi đơn tốt nhất trong nhóm đã chọn
                    pure_diffs = solvent_matrix - target_vec

                    pure_ra = np.sqrt(
                        4.0 * pure_diffs[:, 0] ** 2
                        + pure_diffs[:, 1] ** 2
                        + pure_diffs[:, 2] ** 2
                    )

                    best_pure_idx = int(np.argmin(pure_ra))
                    best_pure_name = selected_solvents[best_pure_idx]
                    best_pure_ra = float(pure_ra[best_pure_idx])

                    if best_pure_ra > 0:
                        ra_improvement = (
                            (best_pure_ra - ra_value) / best_pure_ra * 100.0
                        )
                    else:
                        ra_improvement = 0.0

                    ranked_mix = sorted(
                        [
                            (selected_solvents[i],
                             float(weights_array[i] * 100.0))
                            for i in range(len(selected_solvents))
                        ],
                        key=lambda item: item[1],
                        reverse=True
                    )

                    main_mix_text = ", ".join(
                        [
                            f"{name} {pct:.1f}%"
                            for name, pct in ranked_mix[:3]
                        ]
                    )

                    analysis_lines = [
                        f"Mô hình đề xuất hỗn hợp gồm {main_mix_text}.",
                        (
                            f"Khoảng cách Hansen của hỗn hợp là "
                            f"Ra = {ra_value:.3f} MPa½. "
                            f"Thành phần đóng góp lớn nhất vào bình phương khoảng cách "
                            f"là {dominant_label} ({dominant_pct:.1f}%)."
                        )
                    ]

                    if ra_value < best_pure_ra - 1e-8:
                        analysis_lines.append(
                            f"So với dung môi đơn gần mục tiêu nhất "
                            f"({best_pure_name}, Ra = {best_pure_ra:.3f} MPa½), "
                            f"hỗn hợp có Ra thấp hơn khoảng "
                            f"{max(0.0, ra_improvement):.1f}% theo mô hình."
                        )
                    else:
                        analysis_lines.append(
                            f"Dung môi đơn {best_pure_name} có Ra = "
                            f"{best_pure_ra:.3f} MPa½. Hỗn hợp hiện tại "
                            "không làm giảm Ra so với dung môi đơn này."
                        )

                    if red_value is None:
                        analysis_lines.append(
                            "Chưa nhập R₀ nên chưa thể tính RED hoặc đánh giá "
                            "vị trí của hỗn hợp so với cầu Hansen."
                        )
                    elif red_value < 1.0:
                        analysis_lines.append(
                            f"RED = {red_value:.3f} < 1: điểm HSP của hỗn hợp "
                            "nằm trong cầu Hansen theo R₀ đã nhập, gợi ý "
                            "khả năng tương thích theo mô hình."
                        )
                    else:
                        analysis_lines.append(
                            f"RED = {red_value:.3f} ≥ 1: điểm HSP của hỗn hợp "
                            "nằm ngoài cầu Hansen theo R₀ đã nhập, gợi ý "
                            "mức tương thích thấp hơn theo mô hình."
                        )

                    st.subheader("5. Phân tích kết quả tính toán")
                    st.info("\n\n".join(analysis_lines))

                    # ---------------------------------------------
                    # 6. TRỰC QUAN HÓA
                    # ---------------------------------------------
                    st.subheader("6. Trực quan hóa không gian Hansen")

                    chart_left, chart_right = st.columns([1, 1.2])

                    with chart_left:
                        radar_df = pd.DataFrame({
                            "Thành phần": ["δD", "δP", "δH"],
                            "Chất mục tiêu": target_vec,
                            "Hỗn hợp ước tính": mix_hsp
                        }).melt(
                            id_vars="Thành phần",
                            var_name="Đối tượng",
                            value_name="HSP (MPa½)"
                        )

                        fig_radar = px.line_polar(
                            radar_df,
                            r="HSP (MPa½)",
                            theta="Thành phần",
                            color="Đối tượng",
                            line_close=True,
                            markers=True,
                            template="plotly_white"
                        )

                        fig_radar.update_traces(
                            fill="toself",
                            opacity=0.65
                        )
                        fig_radar.update_layout(
                            margin=dict(l=25, r=25, t=35, b=35)
                        )

                        st.plotly_chart(
                            fig_radar,
                            use_container_width=True
                        )

                    with chart_right:
                        fig_3d = go.Figure()

                        fig_3d.add_trace(go.Scatter3d(
                            x=[target_vec[0]],
                            y=[target_vec[1]],
                            z=[target_vec[2]],
                            mode="markers+text",
                            marker=dict(size=9, color="red", symbol="diamond"),
                            name="Chất mục tiêu",
                            text=[target_name],
                            textposition="top center"
                        ))

                        fig_3d.add_trace(go.Scatter3d(
                            x=solvent_matrix[:, 0],
                            y=solvent_matrix[:, 1],
                            z=solvent_matrix[:, 2],
                            mode="markers+text",
                            marker=dict(size=5, color="gray"),
                            name="Dung môi thành phần",
                            text=selected_solvents,
                            textposition="bottom center"
                        ))

                        fig_3d.add_trace(go.Scatter3d(
                            x=[mix_hsp[0]],
                            y=[mix_hsp[1]],
                            z=[mix_hsp[2]],
                            mode="markers+text",
                            marker=dict(size=10, color="blue"),
                            name="Hỗn hợp ước tính",
                            text=["Hỗn hợp"],
                            textposition="top center"
                        ))

                        fig_3d.add_trace(go.Scatter3d(
                            x=[target_vec[0], mix_hsp[0]],
                            y=[target_vec[1], mix_hsp[1]],
                            z=[target_vec[2], mix_hsp[2]],
                            mode="lines",
                            line=dict(color="purple", width=4, dash="dash"),
                            name=f"Khoảng cách Ra = {ra_value:.2f}"
                        ))

                        fig_3d.update_layout(
                            scene=dict(
                                xaxis_title="δD – Phân tán",
                                yaxis_title="δP – Phân cực",
                                zaxis_title="δH – Liên kết hydro"
                            ),
                            margin=dict(l=5, r=5, b=5, t=25),
                            legend=dict(orientation="h", y=-0.12)
                        )

                        st.plotly_chart(
                            fig_3d,
                            use_container_width=True
                        )

                    st.caption(
                        "Lưu ý: Ra thấp hơn thể hiện khoảng cách HSP nhỏ hơn theo mô hình, "
                        "không đồng nghĩa với hiệu suất chiết cao hơn. "
                        "Cần kiểm chứng bằng thí nghiệm độ tan và chiết tách."
                    )

        elif target_valid and r0_error:
            st.info("Hãy sửa thông số R₀ hoặc để trống để tiếp tục tính toán.")

        else:
            st.info(
                "Nhập đầy đủ thông số HSP của chất mục tiêu để mở phần "
                "phối trộn và tối ưu hóa."
            )

    except Exception as e:
        st.error(
            f"❌ Có lỗi trong Module 5: {e}. "
            "Hãy kiểm tra thông số HSP, bảng dung môi và tỷ lệ phối trộn.)
  
# --- MODULE 6: ĐỘNG HỌC CHIẾT TÁCH ---
elif page in ["6. Động học chiết tách", "6. Động học Chiết tách"]:
    import numpy as np
    import pandas as pd
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    import streamlit as st

    try:
        st.title("📈 Mô phỏng Động học & Vận tốc Chiết tách")

        st.warning(
            "**PHẠM VI ĐÁNH GIÁ: MÔ PHỎNG TOÁN HỌC – KHÔNG PHẢI KẾT QUẢ THỰC NGHIỆM.**\n\n"
            "Đường cong và các thông số được tính từ mô hình giả bậc hai (Pseudo-second-order). "
            "Nếu chưa được xác định bằng thí nghiệm, qₑ và k₂ chỉ là tham số giả định để khảo sát "
            "hành vi của mô hình. Khối lượng quy đổi là giá trị lý thuyết, không phải lượng alkaloid "
            "đã thực sự chiết thu."
        )

        with st.sidebar:
            st.markdown("---")
            st.markdown("### 📖 Hướng dẫn Module 6")
            st.info(
                "1. Nhập tên hợp chất và khối lượng nguyên liệu giả định.\n"
                "2. Nhập qₑ và k₂ để khảo sát mô hình động học.\n"
                "3. Chọn khoảng thời gian mô phỏng.\n"
                "4. Theo dõi qₜ, vận tốc tức thời và các mốc t₅₀, t₈₀, t₉₀.\n"
                "5. Xem bảng dữ liệu tính toán và tải kết quả nếu cần.\n\n"
                "Lưu ý: Các mốc thời gian chỉ có ý nghĩa trong phạm vi tham số mô hình."
            )

        st.markdown(
            "Module 6 mô phỏng sự thay đổi dung lượng giải phóng/thu hồi giả định theo thời gian "
            "bằng mô hình **Pseudo-second-order (PSO)**. Mục tiêu là khảo sát xu hướng tiến tới "
            "giá trị cân bằng và sự thay đổi vận tốc theo thời gian, không xác định trực tiếp "
            "động học chiết thực tế của alkaloid từ lá sen."
        )

        with st.expander("📖 Cơ sở toán học và giả định mô hình", expanded=False):
            st.markdown("**1. Phương trình vi phân:**")
            st.latex(r"\frac{dq_t}{dt}=k_2(q_e-q_t)^2")

            st.markdown("**2. Dạng tích phân:**")
            st.latex(r"q_t=\frac{k_2q_e^2t}{1+k_2q_et}")

            st.markdown("**3. Vận tốc tức thời:**")
            st.latex(
                r"v_t=\frac{dq_t}{dt}"
                r"=\frac{k_2q_e^2}{(1+k_2q_et)^2}"
            )

            st.markdown("**4. Vận tốc ban đầu:**")
            st.latex(r"h_0=k_2q_e^2")

            st.markdown("**5. Thời gian đạt tỷ lệ x% của qₑ:**")
            st.latex(
                r"t_x=\frac{x}{100-x}\times\frac{1}{k_2q_e}"
            )

            st.markdown(
                """
                **Ý nghĩa tham số:**
                - \(q_t\): dung lượng tại thời điểm t (mg/g).
                - \(q_e\): dung lượng cân bằng giả định (mg/g).
                - \(k_2\): hằng số tốc độ mô hình (g/mg.phút).
                - \(h_0\): vận tốc ban đầu theo phương trình.
                """
            )

            st.caption(
                "Mô hình PSO là dạng phương trình động học thực nghiệm thường được sử dụng "
                "trong nghiên cứu hấp phụ. Việc áp dụng vào mô phỏng quá trình chiết tách "
                "không tự chứng minh cơ chế chiết tuân theo PSO. Cần dữ liệu thực nghiệm "
                "để đánh giá mức độ phù hợp của mô hình."
            )

        st.divider()

        # -----------------------------------------------------
        # 1. THIẾT LẬP THAM SỐ
        # -----------------------------------------------------
        st.subheader("1. Thiết lập tham số mô phỏng")

        st.caption(
            "Các giá trị mặc định bên dưới chỉ là ví dụ để chạy thử mô hình. "
            "Hãy thay bằng thông số có nguồn hoặc dữ liệu thực nghiệm nếu đã xác định."
        )

        col_input1, col_input2 = st.columns([1, 2])

        with col_input1:
            target_name = st.text_input(
                "Tên hợp chất mục tiêu",
                value="Nuciferine",
                key="m6_target_name_v2"
            )

            sample_mass = st.number_input(
                "Khối lượng nguyên liệu giả định (g)",
                min_value=0.1,
                value=100.0,
                step=10.0,
                key="m6_sample_mass_v2"
            )

            max_time = st.number_input(
                "Thời gian mô phỏng tối đa (phút)",
                min_value=10,
                max_value=100000,
                value=120,
                step=10,
                key="m6_max_time_v2"
            )

        with col_input2:
            st.markdown("**Tham số đầu vào của mô hình**")

            c1, c2 = st.columns(2)

            qe = c1.number_input(
                "Dung lượng cân bằng qₑ (mg/g)",
                min_value=0.001,
                value=25.0,
                step=0.5,
                format="%.3f",
                key="m6_qe_v2"
            )

            k2 = c2.number_input(
                "Hằng số tốc độ k₂ (g/mg.phút)",
                min_value=0.000001,
                value=0.0150,
                step=0.001,
                format="%.6f",
                key="m6_k2_v2"
            )

        parameter_source = st.radio(
            "Nguồn gốc tham số qₑ và k₂",
            [
                "Tham số giả định để khảo sát mô hình",
                "Tham số xác định từ dữ liệu thực nghiệm"
            ],
            horizontal=True,
            key="m6_parameter_source_v2"
        )

        if parameter_source == "Tham số xác định từ dữ liệu thực nghiệm":
            st.info(
                "Chỉ chọn mục này khi qₑ và k₂ đã được xác định bằng cách khớp mô hình "
                "với dữ liệu thực nghiệm. Module hiện tại không tự thực hiện bước khớp dữ liệu."
            )
            st.caption(
                "Cần lưu trữ nguồn dữ liệu, điều kiện thí nghiệm và kết quả hồi quy "
                "để có thể kiểm tra tính phù hợp của tham số."
            )

        else:
            st.info(
                "Kết quả dưới đây là khảo sát lý thuyết theo tham số giả định, "
                "không đại diện cho hiệu suất chiết thực tế."
            )

        # -----------------------------------------------------
        # 2. TÍNH TOÁN MÔ HÌNH
        # -----------------------------------------------------
        if not str(target_name).strip():
            st.error("Hãy nhập tên hợp chất mục tiêu.")

        elif qe <= 0 or k2 <= 0 or sample_mass <= 0:
            st.error("qₑ, k₂ và khối lượng nguyên liệu phải lớn hơn 0.")

        else:
            h0 = k2 * qe ** 2

            t_50 = 1.0 / (k2 * qe)
            t_80 = 4.0 / (k2 * qe)
            t_90 = 9.0 / (k2 * qe)
            t_95 = 19.0 / (k2 * qe)

            milestone_all = [
                (t_50, "50%"),
                (t_80, "80%"),
                (t_90, "90%"),
                (t_95, "95%")
            ]

            milestone_times = [
                t for t, _ in milestone_all if t <= max_time
            ]

            raw_time_steps = np.concatenate([
                np.linspace(0, max_time, 300),
                np.array(milestone_times, dtype=float)
            ])

            time_steps = np.sort(
                np.unique(np.round(raw_time_steps, 6))
            )

            qt = (
                k2 * qe ** 2 * time_steps
            ) / (
                1 + k2 * qe * time_steps
            )

            velocity = (
                k2 * qe ** 2
            ) / (
                1 + k2 * qe * time_steps
            ) ** 2

            simulated_fraction = qt / qe
            simulated_percent = simulated_fraction * 100.0

            # Khối lượng quy đổi theo giả định q_t áp dụng cho toàn bộ mẫu
            theoretical_mass_mg = qt * sample_mass
            theoretical_mass_g = theoretical_mass_mg / 1000.0

            # -------------------------------------------------
            # 3. DASHBOARD
            # -------------------------------------------------
            st.subheader(
                f"2. Kết quả mô phỏng: {target_name}"
            )

            m1, m2, m3, m4 = st.columns(4)

            m1.metric(
                "Vận tốc ban đầu h₀",
                f"{h0:.4f}",
                help="Đơn vị: mg/g.phút"
            )

            m2.metric(
                "Thời gian t₅₀",
                f"{t_50:.2f} phút"
            )

            m3.metric(
                "Thời gian t₈₀",
                f"{t_80:.2f} phút"
            )

            m4.metric(
                "Thời gian t₉₀",
                f"{t_90:.2f} phút"
            )

            st.caption(
                "Các mốc t₅₀, t₈₀ và t₉₀ được suy ra từ phương trình, "
                "không phải thời gian chiết tối ưu đã được xác nhận."
            )

            # -------------------------------------------------
            # 4. BIỂU ĐỒ ĐỘNG HỌC
            # -------------------------------------------------
            st.subheader("3. Đồ thị dung lượng và vận tốc theo thời gian")

            fig = make_subplots(
                specs=[[{"secondary_y": True}]]
            )

            fig.add_trace(
                go.Scatter(
                    x=time_steps,
                    y=qt,
                    name="Dung lượng mô hình qₜ",
                    mode="lines",
                    line=dict(width=3),
                    fill="tozeroy"
                ),
                secondary_y=False
            )

            fig.add_trace(
                go.Scatter(
                    x=time_steps,
                    y=velocity,
                    name="Vận tốc mô hình vₜ",
                    mode="lines",
                    line=dict(width=2, dash="dot")
                ),
                secondary_y=True
            )

            for t_val, label in milestone_all[:3]:
                if t_val <= max_time:
                    q_val = qe * float(label.strip("%")) / 100.0

                    fig.add_trace(
                        go.Scatter(
                            x=[t_val],
                            y=[q_val],
                            mode="markers+text",
                            marker=dict(size=9, symbol="diamond"),
                            text=[f"{label} – {t_val:.1f} phút"],
                            textposition="top left",
                            showlegend=False
                        ),
                        secondary_y=False
                    )

                    fig.add_vline(
                        x=t_val,
                        line_dash="dash",
                        opacity=0.5
                    )

            fig.add_hline(
                y=qe,
                line_dash="solid",
                annotation_text=f"qₑ giả định = {qe:.2f} mg/g",
                secondary_y=False
            )

            fig.update_layout(
                title="Mô phỏng Pseudo-second-order",
                hovermode="x unified",
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="right",
                    x=1
                )
            )

            fig.update_xaxes(title_text="Thời gian (phút)")
            fig.update_yaxes(
                title_text="Dung lượng qₜ (mg/g)",
                secondary_y=False
            )
            fig.update_yaxes(
                title_text="Vận tốc vₜ (mg/g.phút)",
                secondary_y=True
            )

            st.plotly_chart(fig, use_container_width=True)

            # -------------------------------------------------
            # 5. PHÂN TÍCH KẾT QUẢ
            # -------------------------------------------------
            st.subheader("4. Phân tích xu hướng mô phỏng")

            time_diff_80_95 = t_95 - t_80
            q_diff_80_95 = 0.15 * qe
            theoretical_increment_mg = q_diff_80_95 * sample_mass

            st.info(
                f"""
                **Phân tích mô hình cho {target_name}:**

                - **Giai đoạn đầu:** Tại t = 0, vận tốc mô hình đạt h₀ = {h0:.4f} mg/g.phút.
                - **Mốc 50%:** Mô hình đạt 50% qₑ tại {t_50:.2f} phút.
                - **Mốc 80%:** Mô hình đạt 80% qₑ tại {t_80:.2f} phút.
                - **Mốc 90%:** Mô hình đạt 90% qₑ tại {t_90:.2f} phút.
                - **Mốc 95%:** Mô hình đạt 95% qₑ tại {t_95:.2f} phút.

                Từ mốc 80% đến 95%, dung lượng mô hình tăng thêm
                {q_diff_80_95:.3f} mg/g trong khoảng {time_diff_80_95:.2f} phút.

                Nếu quy đổi theo khối lượng nguyên liệu giả định {sample_mass:.1f} g,
                phần tăng thêm tương ứng {theoretical_increment_mg:.2f} mg theo mô hình.

                **Lưu ý:** Đây chỉ là so sánh toán học giữa các mốc của đường cong.
                Chưa thể kết luận mức tăng này có đáng để kéo dài thời gian chiết hay không,
                vì mô hình chưa tính chi phí năng lượng, độ ổn định hoạt chất,
                điều kiện thiết bị và hiệu suất thu hồi thực tế.
                """
            )

            # -------------------------------------------------
            # 6. BẢNG DỮ LIỆU MÔ PHỎNG
            # -------------------------------------------------
            st.subheader("5. Bảng dữ liệu mô phỏng")

            notes = []

            for t in time_steps:
                note = ""

                for milestone_t, label in milestone_all:
                    if np.isclose(t, milestone_t, atol=1e-4):
                        note = f"Mốc {label}"
                        break

                notes.append(note)

            df_display = pd.DataFrame({
                "Thời gian (phút)": np.round(time_steps, 3),
                "Dung lượng qₜ (mg/g)": np.round(qt, 5),
                "Vận tốc vₜ (mg/g.phút)": np.round(velocity, 6),
                "Tỷ lệ so với qₑ (%)": np.round(simulated_percent, 3),
                "Khối lượng quy đổi lý thuyết (mg)": np.round(
                    theoretical_mass_mg, 4
                ),
                "Ghi chú": notes
            })

            st.dataframe(
                df_display,
                use_container_width=True,
                hide_index=True
            )

            csv_data = df_display.to_csv(
                index=False
            ).encode("utf-8-sig")

            st.download_button(
                "⬇️ Tải bảng dữ liệu mô phỏng CSV",
                data=csv_data,
                file_name="Module_6_Du_lieu_mo_phong_PSO.csv",
                mime="text/csv"
            )

            st.caption(
                "Khối lượng quy đổi được tính bằng qₜ × khối lượng mẫu. "
                "Đây là phép quy đổi theo giả định đồng nhất, không phải số liệu "
                "định lượng hoạt chất thu được từ thí nghiệm."
            )

    except Exception as e:
        st.error(
            f"❌ Có lỗi trong Module 6: {e}. "
            "Hãy kiểm tra tham số đầu vào và cấu hình biểu đồ."
        )

# --- MODULE 7: DỰ TOÁN QUY MÔ & KINH TẾ ---
elif page in [
    "7. Dự toán Quy mô & Kinh tế",
    "7. Dự toán quy mô & Kinh tế",
    "7. Dự toán Quy mô & Kinh tế & Tối ưu hóa"
] or "7. Dự toán" in page:

    import numpy as np
    import pandas as pd
    import plotly.graph_objects as go
    import streamlit as st
    from scipy.optimize import minimize

    try:
        st.title(
            "💰 Module 7: Dự toán Quy mô, Tối ưu hóa Kinh tế & Chi phí Sản xuất"
        )

        st.warning(
            "**PHẠM VI ĐÁNH GIÁ: MÔ HÌNH DỰ TOÁN VÀ TỐI ƯU HÓA LÝ THUYẾT – "
            "KHÔNG PHẢI KẾT QUẢ SẢN XUẤT THỰC TẾ.**\n\n"
            "Kết quả phụ thuộc vào đơn giá, định mức điện, hàm lượng hoạt chất, "
            "hiệu suất thu hồi và giới hạn quy mô do người dùng nhập. "
            "Mô hình chưa được kiểm chứng bằng quy trình chiết xuất thực nghiệm."
        )

        with st.sidebar:
            st.markdown("---")
            st.markdown("### 📖 Hướng dẫn Module 7")
            st.info(
                "1. Nhập đơn giá nguyên liệu, dung môi và điện năng.\n"
                "2. Nhập hàm lượng hoạt chất giả định và sản lượng mục tiêu.\n"
                "3. Thiết lập giới hạn khối lượng nguyên liệu và thể tích dung môi.\n"
                "4. Nhập hiệu suất thu hồi giả định.\n"
                "5. Chạy SLSQP để tìm nghiệm có chi phí mô hình thấp nhất.\n"
                "6. Xem cơ cấu chi phí, contour và phân tích độ nhạy.\n\n"
                "Lưu ý: Kết quả là dự toán theo giả định đầu vào, không phải báo giá "
                "hoặc chi phí sản xuất đã được xác nhận."
            )

        st.markdown(
            "Module 7 xây dựng mô hình dự toán chi phí và tối ưu hóa có ràng buộc "
            "bằng thuật toán **SLSQP (SciPy)**. Mục tiêu là tìm cấu hình khối lượng "
            "nguyên liệu và thể tích dung môi có chi phí tính toán thấp nhất, "
            "đồng thời đáp ứng mức sản lượng mục tiêu trong phạm vi mô hình."
        )

        with st.expander(
            "📖 Cơ sở toán học và giả định mô hình",
            expanded=False
        ):
            st.markdown("**1. Hàm mục tiêu chi phí:**")
            st.latex(
                r"C(m,v)=mP_{\mathrm{raw}}"
                r"+vP_{\mathrm{solvent}}"
                r"+0.15vP_{\mathrm{elec}}"
            )

            st.markdown("**2. Sản lượng hoạt chất mô hình:**")
            st.latex(
                r"Y(m)=m\times k\times\eta"
            )

            st.markdown("**3. Ràng buộc sản lượng:**")
            st.latex(
                r"m\times k\times\eta\geq Y_{\min}"
            )

            st.markdown("**4. Giới hạn biến:**")
            st.latex(
                r"m_{\min}\leq m\leq m_{\max}"
            )
            st.latex(
                r"v_{\min}\leq v\leq v_{\max}"
            )

            st.markdown(
                """
                **Ý nghĩa các tham số:**
                - m: khối lượng nguyên liệu khô (kg).
                - v: thể tích dung môi (L).
                - P_raw: đơn giá nguyên liệu (VNĐ/kg).
                - P_solvent: đơn giá dung môi (VNĐ/L).
                - P_elec: đơn giá điện (VNĐ/kWh).
                - k: hàm lượng hoạt chất giả định (mg/kg).
                - η: hiệu suất thu hồi giả định, dạng số từ 0 đến 1.
                - Y_min: sản lượng mục tiêu tối thiểu (mg).
                """
            )

            st.caption(
                "Trong phiên bản mô hình này, hiệu suất η được nhập độc lập và "
                "không phụ thuộc vào thể tích dung môi. Điện năng được ước tính "
                "theo định mức tuyến tính 0,15 kWh/L. Đây là các giả định đơn giản "
                "để minh họa bài toán tối ưu, không phải định mức thiết bị đã được đo."
            )

        # -----------------------------------------------------
        # 1. NHẬP THÔNG SỐ
        # -----------------------------------------------------
        st.subheader("1. Thiết lập thông số đầu vào")

        col_in1, col_in2, col_in3 = st.columns(3)

        with col_in1:
            st.markdown("**🏷️ Đơn giá đầu vào**")

            price_raw = st.number_input(
                "Giá nguyên liệu khô (VNĐ/kg)",
                min_value=0,
                value=50000,
                step=5000,
                key="m7_price_raw_v2"
            )

            price_solvent = st.number_input(
                "Giá dung môi (VNĐ/L)",
                min_value=0,
                value=35000,
                step=2000,
                key="m7_price_solvent_v2"
            )

            price_elec = st.number_input(
                "Giá điện (VNĐ/kWh)",
                min_value=0,
                value=2500,
                step=100,
                key="m7_price_elec_v2"
            )

        with col_in2:
            st.markdown("**🔬 Nguyên liệu và sản lượng mục tiêu**")

            target_compound = st.text_input(
                "Tên hợp chất mục tiêu",
                value="Nuciferine",
                key="m7_target_compound_v2"
            )

            raw_material_name = st.text_input(
                "Tên nguyên liệu",
                value="Lá sen khô",
                key="m7_raw_material_v2"
            )

            k_content = st.number_input(
                "Hàm lượng giả định (mg/kg)",
                min_value=0.001,
                value=150.0,
                step=10.0,
                format="%.3f",
                key="m7_k_content_v2"
            )

            target_yield_mg = st.number_input(
                "Sản lượng mục tiêu Ymin (mg)",
                min_value=0.001,
                value=500.0,
                step=50.0,
                format="%.3f",
                key="m7_target_yield_v2"
            )

        with col_in3:
            st.markdown("**🎛️ Giới hạn quy mô mô hình**")

            scale_leaf = st.slider(
                "Khoảng khối lượng nguyên liệu (kg)",
                min_value=1,
                max_value=100,
                value=(1, 50),
                key="m7_scale_leaf_v2"
            )

            vol_solvent = st.slider(
                "Khoảng thể tích dung môi (L)",
                min_value=1,
                max_value=500,
                value=(10, 200),
                key="m7_vol_solvent_v2"
            )

            recovery_eff_pct = st.slider(
                "Hiệu suất thu hồi giả định (%)",
                min_value=1.0,
                max_value=100.0,
                value=80.0,
                step=1.0,
                key="m7_recovery_eff_v2"
            )

        st.divider()

        # -----------------------------------------------------
        # 2. KIỂM TRA DỮ LIỆU ĐẦU VÀO
        # -----------------------------------------------------
        st.subheader("2. Kiểm tra tính khả thi của mô hình")

        eta_decimal = recovery_eff_pct / 100.0

        max_possible_yield = (
            scale_leaf[1] * k_content * eta_decimal
        )

        min_required_mass = (
            target_yield_mg / (k_content * eta_decimal)
        )

        check1, check2, check3 = st.columns(3)

        check1.metric(
            "Sản lượng tối đa theo giả định",
            f"{max_possible_yield:,.2f} mg"
        )

        check2.metric(
            "Khối lượng tối thiểu cần có",
            f"{min_required_mass:.2f} kg"
        )

        check3.metric(
            "Hiệu suất giả định",
            f"{recovery_eff_pct:.1f}%"
        )

        feasible = (
            max_possible_yield >= target_yield_mg
            and min_required_mass <= scale_leaf[1]
        )

        if not feasible:
            st.error(
                "Miền khả thi không đáp ứng mục tiêu sản lượng. "
                "Theo các thông số đã nhập, sản lượng tối đa tại khối lượng "
                f"{scale_leaf[1]} kg chỉ đạt {max_possible_yield:,.2f} mg, "
                f"thấp hơn mục tiêu {target_yield_mg:,.2f} mg. "
                "Hãy kiểm tra lại các giả định đầu vào hoặc giới hạn quy mô."
            )

        else:
            st.success(
                "Các thông số hiện tại tạo ra miền khả thi theo phương trình "
                "sản lượng của mô hình."
            )

        # -----------------------------------------------------
        # 3. CHẠY TỐI ƯU SLSQP
        # -----------------------------------------------------
        st.subheader("3. Tối ưu hóa chi phí bằng SLSQP")

        st.caption(
            "Thuật toán tìm nghiệm số trong miền ràng buộc. "
            "Kết quả không mặc nhiên chứng minh tối ưu toàn cục."
        )

        if st.button(
            "🚀 Chạy mô hình tối ưu hóa",
            type="primary",
            key="m7_run_optimization_v2"
        ):

            if not str(target_compound).strip():
                st.error("Hãy nhập tên hợp chất mục tiêu.")

            elif not str(raw_material_name).strip():
                st.error("Hãy nhập tên nguyên liệu.")

            elif not feasible:
                st.error(
                    "Không thể chạy tối ưu hóa vì miền khả thi không đáp ứng "
                    "mức sản lượng mục tiêu."
                )

            else:

                def objective(x):
                    m, v = x
                    electricity_kwh = 0.15 * v

                    return (
                        m * price_raw
                        + v * price_solvent
                        + electricity_kwh * price_elec
                    )

                def production_constraint(x):
                    m, v = x
                    return (
                        m * k_content * eta_decimal
                        - target_yield_mg
                    )

                constraints = [
                    {
                        "type": "ineq",
                        "fun": production_constraint
                    }
                ]

                bounds = [
                    scale_leaf,
                    vol_solvent
                ]

                # Khởi tạo ở gần biên khả thi để tăng khả năng hội tụ
                x0 = [
                    min(
                        max(min_required_mass, scale_leaf[0]),
                        scale_leaf[1]
                    ),
                    vol_solvent[0]
                ]

                result = minimize(
                    objective,
                    x0=x0,
                    method="SLSQP",
                    bounds=bounds,
                    constraints=constraints,
                    options={
                        "maxiter": 1000,
                        "ftol": 1e-9,
                        "disp": False
                    }
                )

                if result.success and np.all(np.isfinite(result.x)):

                    opt_m, opt_v = result.x

                    opt_cost = float(objective(result.x))

                    est_output_mg = (
                        opt_m * k_content * eta_decimal
                    )

                    cost_raw_val = opt_m * price_raw
                    cost_solvent_val = opt_v * price_solvent
                    cost_elec_val = opt_v * 0.15 * price_elec

                    unit_cost_vnd_per_mg = (
                        opt_cost / est_output_mg
                        if est_output_mg > 0 else 0.0
                    )

                    st.success(
                        "Thuật toán SLSQP đã hội tụ và tìm được nghiệm "
                        "thỏa mãn các ràng buộc của mô hình."
                    )

                    st.caption(
                        "Đây là nghiệm số của hàm mục tiêu và các giả định đầu vào, "
                        "không phải bằng chứng về chi phí tối thiểu trong sản xuất thực tế."
                    )

                    # -----------------------------------------
                    # 4. DASHBOARD KẾT QUẢ
                    # -----------------------------------------
                    st.subheader("4. Kết quả tối ưu hóa trong mô hình")

                    m1, m2, m3, m4 = st.columns(4)

                    m1.metric(
                        "Khối lượng nguyên liệu",
                        f"{opt_m:.2f} kg"
                    )

                    m2.metric(
                        "Thể tích dung môi",
                        f"{opt_v:.2f} L"
                    )

                    m3.metric(
                        "Tổng chi phí mô hình",
                        f"{opt_cost:,.0f} VNĐ"
                    )

                    m4.metric(
                        "Chi phí quy đổi",
                        f"{unit_cost_vnd_per_mg:,.2f} VNĐ/mg"
                    )

                    st.write(
                        f"**Sản lượng tính toán theo giả định:** "
                        f"{est_output_mg:,.2f} mg."
                    )

                    # -----------------------------------------
                    # 5. CƠ CẤU CHI PHÍ
                    # -----------------------------------------
                    st.subheader("5. Phân tích cấu thành chi phí")

                    cost_total_check = (
                        cost_raw_val
                        + cost_solvent_val
                        + cost_elec_val
                    )

                    if cost_total_check > 0:
                        cost_share_raw = (
                            cost_raw_val / cost_total_check * 100
                        )
                        cost_share_solvent = (
                            cost_solvent_val / cost_total_check * 100
                        )
                        cost_share_elec = (
                            cost_elec_val / cost_total_check * 100
                        )
                    else:
                        cost_share_raw = 0.0
                        cost_share_solvent = 0.0
                        cost_share_elec = 0.0

                    c1, c2, c3 = st.columns(3)

                    c1.metric(
                        "Nguyên liệu",
                        f"{cost_raw_val:,.0f} VNĐ",
                        f"{cost_share_raw:.1f}%"
                    )

                    c2.metric(
                        "Dung môi",
                        f"{cost_solvent_val:,.0f} VNĐ",
                        f"{cost_share_solvent:.1f}%"
                    )

                    c3.metric(
                        "Điện năng",
                        f"{cost_elec_val:,.0f} VNĐ",
                        f"{cost_share_elec:.1f}%"
                    )

                    col_chart1, col_chart2 = st.columns(2)

                    with col_chart1:
                        fig_pie = go.Figure(
                            data=[
                                go.Pie(
                                    labels=[
                                        "Nguyên liệu",
                                        "Dung môi",
                                        "Điện năng"
                                    ],
                                    values=[
                                        cost_raw_val,
                                        cost_solvent_val,
                                        cost_elec_val
                                    ],
                                    hole=0.4
                                )
                            ]
                        )

                        fig_pie.update_layout(
                            title_text="Tỷ trọng chi phí trong mô hình",
                            legend=dict(
                                orientation="h",
                                y=-0.1
                            )
                        )

                        st.plotly_chart(
                            fig_pie,
                            use_container_width=True
                        )

                    # -----------------------------------------
                    # 6. CONTOUR CHI PHÍ
                    # -----------------------------------------
                    with col_chart2:

                        m_grid = np.linspace(
                            scale_leaf[0],
                            scale_leaf[1],
                            80
                        )

                        v_grid = np.linspace(
                            vol_solvent[0],
                            vol_solvent[1],
                            80
                        )

                        M, V = np.meshgrid(m_grid, v_grid)

                        Z_cost = (
                            M * price_raw
                            + V * price_solvent
                            + V * 0.15 * price_elec
                        )

                        fig_contour = go.Figure()

                        fig_contour.add_trace(
                            go.Contour(
                                z=Z_cost,
                                x=m_grid,
                                y=v_grid,
                                colorscale="Viridis",
                                colorbar=dict(
                                    title="Chi phí (VNĐ)"
                                )
                            )
                        )

                        # Đường biên sản lượng tối thiểu
                        if (
                            scale_leaf[0]
                            <= min_required_mass
                            <= scale_leaf[1]
                        ):
                            fig_contour.add_vline(
                                x=min_required_mass,
                                line_dash="dash",
                                line_color="red",
                                annotation_text="Biên sản lượng tối thiểu"
                            )

                        fig_contour.add_trace(
                            go.Scatter(
                                x=[opt_m],
                                y=[opt_v],
                                mode="markers+text",
                                marker=dict(
                                    size=13,
                                    symbol="star",
                                    color="red"
                                ),
                                text=["Nghiệm SLSQP"],
                                textposition="top center",
                                name="Nghiệm SLSQP"
                            )
                        )

                        fig_contour.update_layout(
                            title="Không gian chi phí theo m và v",
                            xaxis_title="Khối lượng nguyên liệu m (kg)",
                            yaxis_title="Thể tích dung môi v (L)"
                        )

                        st.plotly_chart(
                            fig_contour,
                            use_container_width=True
                        )

                    # -----------------------------------------
                    # 7. PHÂN TÍCH ĐỘ NHẠY
                    # -----------------------------------------
                    st.subheader("6. Phân tích độ nhạy chi phí")

                    # Giữ nguyên cấu hình tối ưu, chỉ thay đổi đơn giá
                    cost_raw_increase = (
                        opt_m * price_raw * 1.2
                        + cost_solvent_val
                        + cost_elec_val
                    )

                    cost_solvent_increase = (
                        cost_raw_val
                        + opt_v * price_solvent * 1.2
                        + cost_elec_val
                    )

                    cost_elec_increase = (
                        cost_raw_val
                        + cost_solvent_val
                        + cost_elec_val * 1.2
                    )

                    raw_sensitivity = (
                        (cost_raw_increase - opt_cost)
                        / opt_cost * 100
                        if opt_cost > 0 else 0.0
                    )

                    solvent_sensitivity = (
                        (cost_solvent_increase - opt_cost)
                        / opt_cost * 100
                        if opt_cost > 0 else 0.0
                    )

                    elec_sensitivity = (
                        (cost_elec_increase - opt_cost)
                        / opt_cost * 100
                        if opt_cost > 0 else 0.0
                    )

                    sensitivity_df = pd.DataFrame({
                        "Yếu tố biến động": [
                            "Giá nguyên liệu tăng 20%",
                            "Giá dung môi tăng 20%",
                            "Giá điện tăng 20%"
                        ],
                        "Mức tăng chi phí mô hình (%)": [
                            raw_sensitivity,
                            solvent_sensitivity,
                            elec_sensitivity
                        ]
                    })

                    st.dataframe(
                        sensitivity_df.style.format({
                            "Mức tăng chi phí mô hình (%)": "{:.2f}%"
                        }),
                        use_container_width=True,
                        hide_index=True
                    )

                    sensitivity_values = {
                        "Nguyên liệu": raw_sensitivity,
                        "Dung môi": solvent_sensitivity,
                        "Điện năng": elec_sensitivity
                    }

                    most_sensitive = max(
                        sensitivity_values,
                        key=sensitivity_values.get
                    )

                    st.info(
                        f"""
                        **Nhận xét theo mô hình:**

                        - Khi giá nguyên liệu tăng 20%, chi phí mô hình tăng khoảng
                          {raw_sensitivity:.2f}% nếu giữ nguyên cấu hình.
                        - Khi giá dung môi tăng 20%, chi phí mô hình tăng khoảng
                          {solvent_sensitivity:.2f}%.
                        - Khi giá điện tăng 20%, chi phí mô hình tăng khoảng
                          {elec_sensitivity:.2f}%.

                        Yếu tố có ảnh hưởng lớn nhất trong ba kịch bản đang xét là
                        **{most_sensitive}**.

                        Đây là phân tích độ nhạy tại cấu hình đã tìm được,
                        chưa phải kết quả tối ưu hóa lại sau khi giá thay đổi.
                        """
                    )

                    # -----------------------------------------
                    # 8. GIẢI THÍCH GIỚI HẠN MÔ HÌNH
                    # -----------------------------------------
                    st.subheader("7. Giới hạn và diễn giải nghiệm")

                    st.warning(
                        """
                        Trong phiên bản mô hình hiện tại:

                        - Sản lượng Y chỉ phụ thuộc vào khối lượng nguyên liệu m,
                          hàm lượng k và hiệu suất thu hồi η.
                        - Thể tích dung môi v chưa xuất hiện trong phương trình sản lượng.
                        - Chi phí tăng theo m và v, vì vậy thuật toán có xu hướng
                          chọn khối lượng và thể tích ở mức thấp nhất vẫn thỏa mãn
                          các ràng buộc.
                        - Hiệu suất thu hồi η được xem là cố định, không được dự đoán
                          từ tỷ lệ dung môi hoặc điều kiện chiết.
                        - Mô hình chưa tính chi phí thiết bị, nhân công, xử lý dung môi,
                          hao hụt, hoàn lưu, bảo quản và các chi phí vận hành khác.

                        Vì vậy, kết quả hiện tại phù hợp để minh họa bài toán dự toán
                        và tối ưu hóa có ràng buộc theo giả định, chưa đủ để xây dựng
                        quy trình sản xuất thực tế.
                        """
                    )

                    # -----------------------------------------
                    # 9. BẢNG TỔNG HỢP
                    # -----------------------------------------
                    with st.expander(
                        "📋 Xem bảng tổng hợp chi phí",
                        expanded=False
                    ):

                        df_summary = pd.DataFrame({
                            "Hạng mục": [
                                f"Nguyên liệu ({raw_material_name})",
                                "Dung môi",
                                "Điện năng",
                                "TỔNG CỘNG"
                            ],
                            "Định mức tính toán": [
                                f"{opt_m:.3f} kg",
                                f"{opt_v:.3f} L",
                                f"{opt_v * 0.15:.3f} kWh",
                                "-"
                            ],
                            "Đơn giá": [
                                f"{price_raw:,.0f} VNĐ/kg",
                                f"{price_solvent:,.0f} VNĐ/L",
                                f"{price_elec:,.0f} VNĐ/kWh",
                                "-"
                            ],
                            "Thành tiền": [
                                f"{cost_raw_val:,.0f} VNĐ",
                                f"{cost_solvent_val:,.0f} VNĐ",
                                f"{cost_elec_val:,.0f} VNĐ",
                                f"{opt_cost:,.0f} VNĐ"
                            ],
                            "Tỷ trọng": [
                                f"{cost_share_raw:.2f}%",
                                f"{cost_share_solvent:.2f}%",
                                f"{cost_share_elec:.2f}%",
                                "100.00%"
                            ]
                        })

                        st.dataframe(
                            df_summary,
                            use_container_width=True,
                            hide_index=True
                        )

                        csv_data = df_summary.to_csv(
                            index=False
                        ).encode("utf-8-sig")

                        st.download_button(
                            "⬇️ Tải bảng dự toán CSV",
                            data=csv_data,
                            file_name="Module_7_Du_toan_chi_phi.csv",
                            mime="text/csv"
                        )

                else:
                    st.error(
                        "SLSQP chưa hội tụ thành công. "
                        "Hãy kiểm tra lại giới hạn biến và thông số đầu vào. "
                        f"Thông báo thuật toán: {result.message}"
                    )

    except Exception as e:
        st.error(
            f"❌ Có lỗi trong Module 7: {e}. "
            "Hãy kiểm tra thông số đầu vào và cấu hình tối ưu hóa."
        )

        )
