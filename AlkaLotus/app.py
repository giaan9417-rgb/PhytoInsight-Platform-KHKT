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
        with st.sidebar:
            st.markdown("---")
            st.markdown("### 📖 Hướng dẫn Module 5")
            st.info(
                "1. Nhập tên chất mục tiêu và ba thông số δD, δP, δH trực tiếp.\n"
                "2. R₀ là tùy chọn; chỉ nhập khi có giá trị phù hợp để tính RED.\n"
                "3. Chọn các dung môi, sau đó tối ưu tỷ lệ bằng SLSQP hoặc nhập tỷ lệ thủ công.\n"
                "4. Đọc phần phân tích tự động để xem thành phần dung môi, khoảng cách Hansen "
                "và yếu tố đóng góp lớn nhất vào độ lệch."
            )

        st.markdown(
            "Module 5 ước lượng độ gần nhau giữa **HSP của chất mục tiêu** và **HSP của hỗn hợp dung môi**. "
            "Đây là công cụ sàng lọc tương thích lý thuyết; không trực tiếp dự đoán hiệu suất chiết hoặc lượng hoạt chất thu hồi."
        )
        with st.expander("📖 Cơ sở toán học và giả định", expanded=False):
            st.markdown("**Khoảng cách Hansen:**")
            st.latex(
                r"R_a=\sqrt{4(\delta_{D,mix}-\delta_{D,t})^2+"
                r"(\delta_{P,mix}-\delta_{P,t})^2+"
                r"(\delta_{H,mix}-\delta_{H,t})^2}"
            )
            st.markdown("**Chỉ số RED (chỉ tính khi người dùng có R₀):**")
            st.latex(r"RED=\frac{R_a}{R_0}")
            st.markdown(
                "RED < 1 nghĩa là điểm HSP hỗn hợp nằm trong cầu Hansen theo R₀ được nhập; "
                "không có nghĩa chắc chắn hòa tan hoàn toàn. Nếu không có R₀, hệ thống chỉ báo cáo Ra."
            )
            st.markdown("**Giả định phối trộn gần lý tưởng:**")
            st.latex(r"\delta_{j,mix}\approx\sum_i\phi_i\delta_{j,i},\quad \sum_i\phi_i=1")
            st.caption(
                "HSP hỗn hợp được ước lượng tuyến tính theo phần thể tích. Mô hình chưa mô tả đầy đủ "
                "tương tác không lý tưởng, nhiệt độ, độ nhớt, khuếch tán hoặc nền nguyên liệu."
            )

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
            for item in catalog if isinstance(item, dict) and str(item.get("Hợp chất", "")).strip()
        ]
        current_selected = st.session_state.get("selected_compound", "")
        name_options = list(dict.fromkeys(catalog_names))
        choose_existing = st.checkbox(
            "Chọn tên từ thư viện Module 4", value=bool(name_options), key="m5_use_m4_name_v5"
        )
        if choose_existing and name_options:
            default_idx = name_options.index(current_selected) if current_selected in name_options else 0
            target_name = st.selectbox("Tên hợp chất mục tiêu", name_options, index=default_idx, key="m5_target_name_catalog_v5")
        else:
            target_name = st.text_input(
                "Nhập tên hợp chất mục tiêu", value=current_selected or "Hợp chất mới",
                key="m5_target_name_custom_v5",
            )

        t1, t2, t3, t4 = st.columns(4)
        target_dD = t1.number_input("δD (MPa½)", min_value=0.0, value=0.0, step=0.1, key="m5_target_dD_direct_v5")
        target_dP = t2.number_input("δP (MPa½)", min_value=0.0, value=0.0, step=0.1, key="m5_target_dP_direct_v5")
        target_dH = t3.number_input("δH (MPa½)", min_value=0.0, value=0.0, step=0.1, key="m5_target_dH_direct_v5")
        r0_text = t4.text_input("R₀ (MPa½, tùy chọn)", value="", key="m5_target_r0_direct_v5", placeholder="Để trống nếu chưa có")

        target_vec = np.array([target_dD, target_dP, target_dH], dtype=float)
        target_valid = bool(str(target_name).strip()) and np.all(np.isfinite(target_vec)) and np.any(target_vec > 0)
        r0_value = None
        if str(r0_text).strip():
            try:
                candidate_r0 = float(str(r0_text).strip().replace(",", "."))
                if np.isfinite(candidate_r0) and candidate_r0 > 0:
                    r0_value = candidate_r0
                else:
                    st.error("R₀ phải là số lớn hơn 0; hãy sửa lại hoặc để trống.")
            except ValueError:
                st.error("R₀ phải được nhập dưới dạng số; hãy sửa lại hoặc để trống.")

        if not target_valid:
            st.warning("Hãy nhập tên chất và bộ thông số δD, δP, δH hợp lệ (không đồng thời bằng 0) để bắt đầu tính toán.")

        st.subheader("2. Thư viện dung môi – có thể nhập/sửa trực tiếp")
        st.caption("Các giá trị ban đầu là bộ tham số tham khảo. Bạn có thể sửa hoặc thêm dòng ngay trong bảng; không cần tải tệp.")
        solvent_df = st.data_editor(
            solvent_defaults,
            key="m5_solvent_editor_direct_v5",
            num_rows="dynamic",
            use_container_width=True,
            hide_index=True,
            column_config={
                "Dung môi": st.column_config.TextColumn("Dung môi", required=True),
                "δD": st.column_config.NumberColumn("δD (MPa½)", min_value=0.0, format="%.2f"),
                "δP": st.column_config.NumberColumn("δP (MPa½)", min_value=0.0, format="%.2f"),
                "δH": st.column_config.NumberColumn("δH (MPa½)", min_value=0.0, format="%.2f"),
            },
        )
        solvent_df = solvent_df.copy()
        solvent_df["Dung môi"] = solvent_df["Dung môi"].fillna("").astype(str).str.strip()
        for col in ["δD", "δP", "δH"]:
            solvent_df[col] = pd.to_numeric(solvent_df[col], errors="coerce")
        solvent_df = solvent_df[
            (solvent_df["Dung môi"] != "")
            & solvent_df[["δD", "δP", "δH"]].notna().all(axis=1)
            & (solvent_df[["δD", "δP", "δH"]] >= 0).all(axis=1)
        ].drop_duplicates(subset=["Dung môi"], keep="last").reset_index(drop=True)

        st.subheader("3. Chọn dung môi và tối ưu tỷ lệ phối trộn")
        if solvent_df.empty:
            st.error("Chưa có dòng dung môi hợp lệ. Hãy nhập ít nhất một dung môi với đủ δD, δP, δH.")
        elif target_valid:
            available_solvents = solvent_df["Dung môi"].tolist()
            default_selected = [s for s in ["Ethanol", "Nước (Water)"] if s in available_solvents]
            selected_solvents = st.multiselect(
                "Chọn dung môi thành phần", available_solvents,
                default=default_selected, key="m5_selected_solvents_direct_v5",
            )
            if not selected_solvents:
                st.warning("Chọn ít nhất một dung môi để tiếp tục.")
            else:
                selected_df = solvent_df.set_index("Dung môi").loc[selected_solvents].reset_index()
                solvent_matrix = selected_df[["δD", "δP", "δH"]].to_numpy(dtype=float)
                ratio_mode = st.radio(
                    "Cách xác định tỷ lệ", ["Tự động tối ưu (SLSQP)", "Nhập tỷ lệ thủ công"],
                    horizontal=True, key="m5_ratio_mode_direct_v5",
                )
                weights_array = None
                optimization_ok = False
                optimization_message = ""

                if ratio_mode == "Tự động tối ưu (SLSQP)":
                    st.caption("SLSQP tìm phần thể tích không âm, tổng bằng 100%, để giảm khoảng cách Hansen Ra.")
                    n_solvents = len(selected_solvents)
                    if n_solvents == 1:
                        weights_array = np.array([1.0])
                        optimization_ok = True
                        optimization_message = "Đã chọn một dung môi; tỷ lệ là 100%."
                    else:
                        def _m5_ra_squared(weights):
                            mix = np.dot(weights, solvent_matrix)
                            delta = mix - target_vec
                            return float(4.0 * delta[0] ** 2 + delta[1] ** 2 + delta[2] ** 2)

                        starts = [np.full(n_solvents, 1.0 / n_solvents)] + [np.eye(n_solvents)[i] for i in range(n_solvents)]
                        solutions = []
                        for initial in starts:
                            result = scipy_minimize(
                                _m5_ra_squared, x0=initial, method="SLSQP",
                                bounds=[(0.0, 1.0)] * n_solvents,
                                constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
                                options={"maxiter": 1000, "ftol": 1e-12, "disp": False},
                            )
                            if result.success and np.all(np.isfinite(result.x)) and np.sum(result.x) > 0:
                                candidate = np.clip(result.x, 0.0, 1.0)
                                candidate /= candidate.sum()
                                solutions.append((_m5_ra_squared(candidate), candidate))
                        if solutions:
                            solutions.sort(key=lambda item: item[0])
                            weights_array = solutions[0][1]
                            optimization_ok = True
                            optimization_message = "Đã tìm được tỷ lệ phối trộn có Ra nhỏ nhất trong các nghiệm khả thi."
                        else:
                            optimization_message = "Chưa tìm được nghiệm khả thi; hãy thử tập dung môi khác hoặc nhập tỷ lệ thủ công."
                else:
                    raw_percentages = []
                    n_solvents = len(selected_solvents)
                    default_pct = int(100 / n_solvents)
                    for idx, solvent_name in enumerate(selected_solvents):
                        default_value = default_pct if idx < n_solvents - 1 else 100 - default_pct * (n_solvents - 1)
                        raw_percentages.append(st.slider(
                            f"Tỷ lệ thể tích {solvent_name} (%)", 0, 100, default_value,
                            key=f"m5_manual_ratio_direct_v5_{idx}_{solvent_name}",
                        ))
                    total_pct = float(sum(raw_percentages))
                    if total_pct > 0:
                        weights_array = np.array(raw_percentages, dtype=float) / total_pct
                        optimization_ok = True
                        optimization_message = "Tỷ lệ thủ công đã được chuẩn hóa về tổng 100%."
                    else:
                        optimization_message = "Tổng tỷ lệ phải lớn hơn 0%."

                if optimization_ok and weights_array is not None:
                    mix_hsp = np.dot(weights_array, solvent_matrix)
                    diff_hsp = mix_hsp - target_vec
                    ra_value = float(np.sqrt(4.0 * diff_hsp[0] ** 2 + diff_hsp[1] ** 2 + diff_hsp[2] ** 2))
                    red_value = ra_value / r0_value if r0_value is not None else None

                    st.success(optimization_message)
                    st.subheader(f"4. Kết quả phối trộn cho {target_name}")
                    mcols = st.columns(3)
                    mcols[0].metric("Khoảng cách Hansen Ra", f"{ra_value:.3f} MPa½")
                    mcols[1].metric("RED", f"{red_value:.3f}" if red_value is not None else "Chưa nhập R₀")
                    mcols[2].metric("Số dung môi", str(len(selected_solvents)))

                    ratio_df = pd.DataFrame({
                        "Dung môi": selected_solvents,
                        "Tỷ lệ thể tích (%)": weights_array * 100.0,
                        "δD": solvent_matrix[:, 0],
                        "δP": solvent_matrix[:, 1],
                        "δH": solvent_matrix[:, 2],
                    })
                    st.markdown("**Tỷ lệ phối trộn đề xuất**")
                    st.dataframe(
                        ratio_df.style.format({"Tỷ lệ thể tích (%)": "{:.2f}%", "δD": "{:.2f}", "δP": "{:.2f}", "δH": "{:.2f}"}),
                        use_container_width=True, hide_index=True,
                    )
                    st.write(
                        f"**HSP hỗn hợp ước tính:** δD = {mix_hsp[0]:.2f}; "
                        f"δP = {mix_hsp[1]:.2f}; δH = {mix_hsp[2]:.2f} MPa½."
                    )

                    # Phân tích động dựa trên kết quả tính thực tế: sai khác theo từng thành phần HSP.
                    contribution = np.array([4.0 * diff_hsp[0] ** 2, diff_hsp[1] ** 2, diff_hsp[2] ** 2], dtype=float)
                    contribution_sum = float(contribution.sum())
                    contribution_pct = contribution / contribution_sum * 100.0 if contribution_sum > 0 else np.zeros(3)
                    contribution_labels = ["δD (phân tán)", "δP (phân cực)", "δH (liên kết hydro)"]
                    dominant_idx = int(np.argmax(contribution))
                    dominant_label = contribution_labels[dominant_idx]
                    dominant_pct = float(contribution_pct[dominant_idx])

                    pure_diffs = solvent_matrix - target_vec
                    pure_ra = np.sqrt(4.0 * pure_diffs[:, 0] ** 2 + pure_diffs[:, 1] ** 2 + pure_diffs[:, 2] ** 2)
                    best_pure_idx = int(np.argmin(pure_ra))
                    best_pure_name = selected_solvents[best_pure_idx]
                    best_pure_ra = float(pure_ra[best_pure_idx])
                    if best_pure_ra > 0:
                        ra_improvement = (best_pure_ra - ra_value) / best_pure_ra * 100.0
                    else:
                        ra_improvement = 0.0

                    ranked_mix = sorted(
                        [(selected_solvents[i], float(weights_array[i] * 100.0)) for i in range(len(selected_solvents))],
                        key=lambda item: item[1], reverse=True,
                    )
                    main_mix_text = ", ".join([f"{name} {pct:.1f}%" for name, pct in ranked_mix[:3]])
                    analysis_lines = [
                        f"Với bộ thông số HSP đã nhập, mô hình đề xuất hỗn hợp gồm {main_mix_text}.",
                        f"HSP hỗn hợp ước tính cho khoảng cách Ra = {ra_value:.3f} MPa½. Thành phần sai khác đóng góp lớn nhất vào Ra là {dominant_label} (khoảng {dominant_pct:.1f}% tổng bình phương khoảng cách).",
                    ]
                    if ra_value < best_pure_ra - 1e-8:
                        analysis_lines.append(
                            f"So với dung môi đơn gần mục tiêu nhất ({best_pure_name}, Ra = {best_pure_ra:.3f} MPa½), hỗn hợp làm giảm Ra khoảng {max(0.0, ra_improvement):.1f}% theo mô hình trung bình HSP tuyến tính."
                        )
                    else:
                        analysis_lines.append(
                            f"Trong nhóm dung môi đơn đã chọn, {best_pure_name} có Ra = {best_pure_ra:.3f} MPa½; phối trộn hiện tại không cải thiện khoảng cách so với dung môi đơn này."
                        )
                    if red_value is None:
                        analysis_lines.append(
                            "Chưa nhập R₀ nên chưa thể tính RED hoặc xác định hỗn hợp nằm trong/ngoài cầu Hansen; hiện chỉ có thể so sánh khoảng cách Ra."
                        )
                    elif red_value < 1.0:
                        analysis_lines.append(
                            f"RED = {red_value:.3f} < 1: điểm HSP hỗn hợp nằm trong cầu Hansen theo R₀ đã nhập, gợi ý tương thích theo mô hình; điều này không khẳng định hòa tan hoàn toàn hay hiệu suất chiết cao."
                        )
                    else:
                        analysis_lines.append(
                            f"RED = {red_value:.3f} ≥ 1: điểm HSP hỗn hợp nằm ngoài cầu Hansen theo R₀ đã nhập, gợi ý tương thích thấp hơn; có thể xem xét thay đổi dung môi hoặc tỷ lệ phối trộn."
                        )
                    analysis_lines.append(
                        "Đây là phân tích tính toán dựa trên HSP đầu vào và giả định phối trộn tuyến tính theo phần thể tích. Cần kiểm chứng bằng thí nghiệm độ tan/chiết tách trước khi kết luận về khả năng ứng dụng thực tế."
                    )
                    st.markdown("---")
                    st.subheader("🧠 5. Phân tích kết quả tối ưu")
                    st.info("\n\n".join(analysis_lines))

                    st.subheader("6. Trực quan hóa không gian Hansen")
                    chart_left, chart_right = st.columns([1, 1.2])
                    with chart_left:
                        radar_df = pd.DataFrame({
                            "Thành phần": ["δD", "δP", "δH"],
                            "Chất mục tiêu": target_vec,
                            "Hỗn hợp": mix_hsp,
                        }).melt(id_vars="Thành phần", var_name="Đối tượng", value_name="HSP (MPa½)")
                        fig_radar = px.line_polar(
                            radar_df, r="HSP (MPa½)", theta="Thành phần", color="Đối tượng",
                            line_close=True, markers=True, template="plotly_white",
                        )
                        fig_radar.update_traces(fill="toself", opacity=0.65)
                        fig_radar.update_layout(margin=dict(l=25, r=25, t=35, b=35))
                        st.plotly_chart(fig_radar, use_container_width=True)
                    with chart_right:
                        fig_3d = go.Figure()
                        fig_3d.add_trace(go.Scatter3d(
                            x=[target_vec[0]], y=[target_vec[1]], z=[target_vec[2]],
                            mode="markers+text", marker=dict(size=9, color="red", symbol="diamond"),
                            name="Chất mục tiêu", text=[target_name], textposition="top center",
                        ))
                        fig_3d.add_trace(go.Scatter3d(
                            x=solvent_matrix[:, 0], y=solvent_matrix[:, 1], z=solvent_matrix[:, 2],
                            mode="markers+text", marker=dict(size=5, color="gray"),
                            name="Dung môi thành phần", text=selected_solvents, textposition="bottom center",
                        ))
                        fig_3d.add_trace(go.Scatter3d(
                            x=[mix_hsp[0]], y=[mix_hsp[1]], z=[mix_hsp[2]],
                            mode="markers+text", marker=dict(size=10, color="blue", symbol="circle"),
                            name="Hỗn hợp ước tính", text=["Hỗn hợp"], textposition="top center",
                        ))
                        fig_3d.add_trace(go.Scatter3d(
                            x=[target_vec[0], mix_hsp[0]], y=[target_vec[1], mix_hsp[1]], z=[target_vec[2], mix_hsp[2]],
                            mode="lines", line=dict(color="purple", width=4, dash="dash"),
                            name=f"Khoảng cách Ra = {ra_value:.2f}",
                        ))
                        fig_3d.update_layout(
                            scene=dict(xaxis_title="δD – Phân tán", yaxis_title="δP – Phân cực", zaxis_title="δH – Liên kết hydro"),
                            margin=dict(l=5, r=5, b=5, t=25), legend=dict(orientation="h", y=-0.12),
                        )
                        st.plotly_chart(fig_3d, use_container_width=True)
                else:
                    st.error(optimization_message or "Không thể xác định tỷ lệ dung môi.")
        else:
            st.info("Nhập đầy đủ thông số HSP của chất mục tiêu để mở phần phối trộn và tối ưu hóa.")

    except Exception as e:
        st.error(f"❌ Có lỗi trong Module 5: {e}. Hãy kiểm tra HSP đầu vào, bảng dung môi và tỷ lệ phối trộn.")

elif page in ["6. Động học chiết tách", "6. Động học Chiết tách"]:
    import numpy as np
    import pandas as pd
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    import streamlit as st

    try:
        st.title("📈 Mô phỏng Động học & Vận tốc Chiết tách")

        # --- HƯỚNG DẪN MODULE 6 ---
        with st.sidebar:
            st.markdown("---")
            st.markdown("### 📖 Hướng dẫn Module 6")
            st.info("""
            **Mục tiêu:** Mô phỏng diễn biến nồng độ và vận tốc chiết tách theo thời gian dựa trên mô hình Động học giả bậc hai (PSO - Pseudo-Second-Order) để tìm điểm dừng kỹ thuật (Cut-off point) tối ưu chi phí và năng lượng.

            **Các bước thực hiện:**
            1. **Thiết lập Cấu hình:** Nhập tên hợp chất mục tiêu, khối lượng nguyên liệu mẫu, thời gian khảo sát, dung lượng bão hòa $q_e$ và hằng số tốc độ $k_2$.
            2. **Theo dõi Báo cáo & Đồ thị:** Quan sát các mốc thời gian quan trọng ($t_{50}, t_{80}, t_{90}$) và đồ thị kép.
            3. **Phân tích Tối ưu Năng lượng:** Đánh giá điểm dừng kỹ thuật khuyến nghị và xuất bảng dữ liệu chi tiết có quy đổi khối lượng thực tế (mg, g).
            """)

        st.markdown("""
        Hệ thống phân tích quá trình chiết tách đa chất dựa trên mô hình **Động học giả bậc hai (Pseudo-second-order - PSO)**. 
        Mô hình này giả định bước quyết định tốc độ chiết tách là quá trình khuếch tán / hấp phụ hóa học qua ranh giới pha.
        """)

        # --- 1. CƠ SỞ TOÁN HỌC ---
        with st.expander("📖 Cơ sở Toán học & Phương trình Động học (PSO)", expanded=False):
            st.markdown("**1. Phương trình vi phân giả bậc 2:**")
            st.latex(r"\frac{dq_t}{dt} = k_2 (q_e - q_t)^2")
            
            st.markdown("**2. Dạng tích phân (Tính nồng độ theo thời gian):**")
            st.latex(r"q_t = \frac{k_2 q_e^2 t}{1 + k_2 q_e t}")
            
            st.markdown("**3. Vận tốc chiết ban đầu ($h_0$ khi $t \rightarrow 0$):**")
            st.latex(r"h_0 = k_2 q_e^2")
            
            st.markdown("**4. Công thức tính Thời gian đạt hiệu suất $x\%$ ($t_x$):**")
            st.latex(r"t_x = \frac{x}{100 - x} \times \frac{1}{k_2 q_e}")
            st.markdown("*Trong đó: $q_e$ là dung lượng cân bằng tối đa (mg/g), $k_2$ là hằng số tốc độ (g/mg.phút).*")

        st.markdown("---")

        # --- 2. GIAO DIỆN NHẬP THÔNG SỐ ---
        st.subheader("⚙️ 1. Thiết lập Cấu hình Thực nghiệm")
        
        col_input1, col_input2 = st.columns([1, 2])
        with col_input1:
            target_name = st.text_input("Tên Hợp chất Mục tiêu:", value="Nuciferine")
            sample_mass = st.number_input("Khối lượng nguyên liệu mẫu m (g):", min_value=0.1, value=100.0, step=10.0, help="Tổng khối lượng dược liệu/nguyên liệu khô đưa vào chiết")
            max_time = st.number_input("Thời gian khảo sát (phút):", min_value=10, max_value=1440, value=120, step=10)
            
        with col_input2:
            st.markdown("**Nhập thông số động học từ thực nghiệm:**")
            c1, c2 = st.columns(2)
            qe = c1.number_input("Dung lượng bão hòa $q_e$ (mg/g):", min_value=0.1, value=25.0, step=0.5, format="%.2f")
            k2 = c2.number_input("Hằng số tốc độ $k_2$ (g/mg.phút):", min_value=0.0001, value=0.0150, step=0.001, format="%.4f")

        # --- 3. XỬ LÝ TOÁN HỌC & ALGORITHM ---
        if qe <= 0 or k2 <= 0 or sample_mass <= 0:
            st.error("Lỗi: Các giá trị $q_e$, $k_2$ và khối lượng nguyên liệu $m$ phải lớn hơn 0.")
        else:
            h0 = k2 * (qe**2)
            t_50 = 1 / (k2 * qe)
            t_80 = 4 / (k2 * qe)
            t_90 = 9 / (k2 * qe)
            t_95 = 19 / (k2 * qe)

            # Chèn các mốc thời gian đặc biệt
            milestone_times = [t for t in [t_50, t_80, t_90, t_95] if t <= max_time]
            raw_time_steps = np.concatenate([np.linspace(0, max_time, 200), milestone_times])
            time_steps = np.sort(np.unique(np.round(raw_time_steps, 4)))

            qt = (k2 * (qe ** 2) * time_steps) / (1 + k2 * qe * time_steps)
            velocity = (k2 * (qe**2)) / ((1 + k2 * qe * time_steps)**2)

            # Tính toán khối lượng chiết được thực tế
            total_mg = qt * sample_mass          # Tổng mg chất chiết được
            total_g = total_mg / 1000.0          # Quy đổi ra g

            # --- 4. DASHBOARD CHỈ SỐ ---
            st.subheader(f"📊 2. Báo cáo Động học: {target_name} ({sample_mass:.1f} g nguyên liệu)")
            
            m1, m2, m3, m4 = st.columns(4)
            m1.metric(label="Vận tốc ban đầu ($h_0$)", value=f"{h0:.3f}", delta="mg/g.phút", delta_color="normal")
            m2.metric(label="Thời gian 50% ($t_{50}$)", value=f"{t_50:.1f} phút", help="Thời gian đạt 1/2 sản lượng")
            m3.metric(label="Thời gian 80% ($t_{80}$)", value=f"{t_80:.1f} phút", help="Ngưỡng bắt đầu bão hòa")
            m4.metric(label="Thời gian 90% ($t_{90}$)", value=f"{t_90:.1f} phút", help="Ngưỡng kinh tế tối đa")

            # --- 5. BIỂU ĐỒ KÉP (ĐÃ ĐỊNH DẠNG ĐẸP KÝ HIỆU TOÁN HỌC Q_T & V_T) ---
            st.subheader("🌌 3. Đồ thị Động học & Vận tốc Tức thời")
            
            fig = make_subplots(specs=[[{"secondary_y": True}]])

            fig.add_trace(
                go.Scatter(x=time_steps, y=qt, name=f"Nồng độ <i>q</i><sub>t</sub> ({target_name})",
                           mode='lines', line=dict(color='blue', width=3),
                           fill='tozeroy', fillcolor='rgba(0, 0, 255, 0.1)'),
                secondary_y=False,
            )

            fig.add_trace(
                go.Scatter(x=time_steps, y=velocity, name="Vận tốc chiết <i>V</i><sub>t</sub>",
                           mode='lines', line=dict(color='red', width=2, dash='dot')),
                secondary_y=True,
            )

            critical_times = [(t_50, "50%"), (t_80, "80%"), (t_90, "90%")]
            for t_val, label in critical_times:
                if t_val <= max_time:
                    q_val = (k2 * (qe ** 2) * t_val) / (1 + k2 * qe * t_val)
                    fig.add_trace(go.Scatter(
                        x=[t_val], y=[q_val], mode='markers+text',
                        marker=dict(color='black', size=8, symbol='diamond'),
                        text=[f"{label} ({t_val:.1f} phút)"], textposition="top left", showlegend=False
                    ), secondary_y=False)
                    
                    fig.add_vline(x=t_val, line_dash="dash", line_color="gray", opacity=0.5)

            fig.add_hline(y=qe, line_dash="solid", line_color="green", annotation_text=f"Max bão hòa (<i>q</i><sub>e</sub> = {qe})", secondary_y=False)

            fig.update_layout(
                title_text="Động học Pseudo-Second-Order: Nồng độ vs. Vận tốc",
                hovermode="x unified",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            fig.update_xaxes(title_text="Thời gian (phút)")
            fig.update_yaxes(title_text="Dung lượng chiết <i>q</i><sub>t</sub> (mg/g)", secondary_y=False, color="blue")
            fig.update_yaxes(title_text="Vận tốc <i>V</i><sub>t</sub> (mg/g.phút)", secondary_y=True, color="red")

            st.plotly_chart(fig, use_container_width=True)

            # --- 6. PHÂN TÍCH CHIẾN LƯỢC SÂU ---
            st.subheader("💡 4. Phân tích Chiến lược & Tối ưu Năng lượng")
            
            time_diff_80_95 = t_95 - t_80
            yield_diff_80_95 = (0.95 * qe) - (0.80 * qe)
            yield_diff_mg = yield_diff_80_95 * sample_mass
            
            st.info(f"""
            **Báo cáo Đánh giá Tối ưu Quy trình cho {target_name} ({sample_mass:.1f} g nguyên liệu):**
            * **Giai đoạn Đột phá (0 đến {t_50:.1f} phút):** Vận tốc chiết cực đại ($h_0 = {h0:.3f}$). Chênh lệch nồng độ lớn giúp rút trích nhanh chóng 50% sản lượng.
            * **Giai đoạn Cản trở không gian ({t_50:.1f} đến {t_80:.1f} phút):** Tốc độ giảm theo hàm mũ (đường nét đứt màu đỏ). Quá trình khuếch tán bị giới hạn.
            * **Giai đoạn Bão hòa lãng phí (Sau {t_80:.1f} phút):** Vận tốc $V_t$ tiệm cận 0. 
            
            **🔥 Khuyến nghị Kinh tế - Kỹ thuật:** 
            Để tăng thêm **15%** hiệu suất (từ 80% lên 95%), hệ thống phải chạy thêm **{time_diff_80_95:.1f} phút**. Điều này tiêu tốn năng lượng điện (gia nhiệt, máy khuấy, siêu âm) không tương xứng với lượng {target_name} thu được thêm ({yield_diff_80_95:.2f} mg/g, tương đương **{yield_diff_mg:.2f} mg** cho {sample_mass:.1f}g nguyên liệu). 
            $\\Rightarrow$ **Điểm dừng kỹ thuật (Cut-off point) tối ưu nhất: {t_80:.1f} phút đến {t_90:.1f} phút.**
            """)

            # --- 7. BẢNG DỮ LIỆU ---
            with st.expander("📋 Xem và Tải bảng Dữ liệu Mô phỏng Chi tiết"):
                notes = []
                for t in time_steps:
                    note = ""
                    if np.isclose(t, t_50, atol=1e-3): note = "⭐ Mốc 50% (t50)"
                    elif np.isclose(t, t_80, atol=1e-3): note = "🎯 Mốc 80% (t80 - Cut-off)"
                    elif np.isclose(t, t_90, atol=1e-3): note = "🏁 Mốc 90% (t90)"
                    elif np.isclose(t, t_95, atol=1e-3): note = "⚠️ Mốc 95% (t95)"
                    notes.append(note)

                df_display = pd.DataFrame({
                    "Thời gian (phút)": np.round(time_steps, 2), 
                    "Dung lượng qt (mg/g)": np.round(qt, 4),
                    "Vận tốc Vt (mg/g.ph)": np.round(velocity, 5),
                    "Hiệu suất (%)": np.round((qt / qe) * 100, 2),
                    f"Tổng thu được ({sample_mass}g mẫu) (mg)": np.round(total_mg, 3),
                    f"Tổng thu được ({sample_mass}g mẫu) (g)": np.round(total_g, 5),
                    "Ghi chú mốc": notes
                })
                st.dataframe(df_display, use_container_width=True)
                
    except Exception as e:
        st.error(f"❌ Có lỗi xảy ra trong quá trình tính toán hoặc hiển thị: {e}")
elif page in ["7. Dự toán Quy mô & Kinh tế", "7. Dự toán quy mô & kinh tế", "7. Dự toán Quy mô & Kinh tế & Tối ưu hóa"] or "7. Dự toán" in page:
    import numpy as np
    import pandas as pd
    import plotly.graph_objects as go
    import plotly.express as px
    from scipy.optimize import minimize
    import streamlit as st

    try:
        st.title("💰 Module 7: Dự toán Quy mô, Tối ưu hóa Kinh tế & Chi phí Sản xuất")

        # --- HƯỚNG DẪN MODULE 7 (ĐỒNG BỘ THEO CÁC MODULE TRƯỚC) ---
        with st.sidebar:
            st.markdown("---")
            st.markdown("### 📖 Hướng dẫn Module 7")
            st.info("""
            **Mục tiêu:** Tối ưu hóa chi phí sản xuất và quy mô vận hành bằng thuật toán Tối ưu hóa phi tuyến có ràng buộc (SLSQP), giúp tìm cấu hình khối lượng nguyên liệu ($m^*$) và thể tích dung môi ($v^*$) có tổng chi phí nhỏ nhất mà vẫn đảm bảo sản lượng hoạt chất đầu ra tối thiểu ($Y_{\min}$).

            **Các bước thực hiện:**
            1. **Thiết lập Thông số Đầu vào:** Nhập đơn giá thị trường (nguyên liệu, dung môi, điện năng), thông số dược liệu, sản lượng mục tiêu $Y_{\min}$ và khoảng giới hạn quy mô thiết bị.
            2. **Kích hoạt Tối ưu hóa:** Nhấn nút chạy thuật toán SLSQP để tìm điểm nghiệm tối ưu toàn cục ($m^*, v^*$) và bóc tách cấu thành chi phí.
            3. **Phân tích Biểu đồ & Độ nhạy:** Quan sát biểu đồ tròn tỷ trọng chi phí, đường mức không gian nghiệm Contour Plot và báo cáo đánh giá độ nhạy biến động giá thị trường.
            """)

        st.markdown("""
        Hệ thống tối ưu hóa chi phí sản xuất tự động dựa trên thuật toán **Tối ưu hóa phi tuyến có ràng buộc (SLSQP)**. 
        Mô hình tìm kiếm cấu hình vận hành $(m^*, v^*)$ tối ưu nhất sao cho **Tổng chi phí sản xuất $C(m,v)$ là nhỏ nhất** nhưng vẫn đảm bảo **đạt sản lượng hoạt chất đầu ra tối thiểu ($Y_{\min}$)**.
        """)

        # --- 1. MÔ HÌNH TOÁN HỌC & CÔNG THỨC KHÁI QUÁT ---
        with st.expander("📖 Cơ sở Toán học & Bài toán Tối ưu hóa Kinh tế - Kỹ thuật", expanded=False):
            st.markdown("**1. Hàm mục tiêu Cực tiểu hóa Tổng chi phí sản xuất $C(m,v)$:**")
            st.latex(r"C(m,v) = (m \times P_{\text{raw}}) + (v \times P_{\text{solvent}}) + (0.15 \times v \times P_{\text{elec}})")
            st.markdown("""
            *Trong đó:*
            * $m$: Khối lượng nguyên liệu dược liệu khô (kg)
            * $P_{\text{raw}}$: Đơn giá nguyên liệu đầu vào (VNĐ/kg)
            * $v$: Thể tích dung môi chiết xuất (Lít)
            * $P_{\text{solvent}}$: Đơn giá dung môi chiết (VNĐ/Lít)
            * $0.15 \times v$: Định mức tiêu thụ điện năng (kWh) tương quan tuyến tính với thể tích gia nhiệt/khuấy trộn
            * $P_{\text{elec}}$: Đơn giá điện năng (VNĐ/kWh)
            """)

            st.markdown("**2. Hệ thống Ràng buộc Kỹ thuật & Sản lượng đầu ra ($Y_{\min}$):**")
            st.latex(r"Y(m,v) = m \times k \times \eta(v,t) \ge Y_{\min}")
            st.markdown("""
            *Trong đó:*
            * $k$: Hàm lượng hoạt chất cơ sở có trong nguyên liệu khô (mg/kg)
            * $\eta(v,t)$: Tỷ lệ / Hiệu suất thu hồi hoạt chất từ quá trình chiết (%)
            * $Y_{\min}$: Mức sản lượng hoạt chất mục tiêu tối thiểu cần thu được (mg)
            """)

            st.markdown("**3. Giới hạn biên thiết bị vận hành:**")
            st.latex(r"m_{\min} \le m \le m_{\max}, \quad v_{\min} \le v \le v_{\max}")

        st.markdown("---")

        # --- 2. GIAO DIỆN NHẬP THÔNG SỐ (ĐA CHẤT & THỊ TRƯỜNG) ---
        st.subheader("⚙️ 1. Thiết lập Thông số Đầu vào & Thị trường")

        col_in1, col_in2, col_in3 = st.columns(3)
        with col_in1:
            st.markdown("**🏷️ Đơn giá Thị trường**")
            price_raw = st.number_input("Giá nguyên liệu khô (VNĐ/kg):", value=50000, step=5000, format="%d")
            price_solvent = st.number_input("Giá dung môi chiết (VNĐ/Lít):", value=35000, step=2000, format="%d")
            price_elec = st.number_input("Giá điện sản xuất (VNĐ/kWh):", value=2500, step=100, format="%d")

        with col_in2:
            st.markdown("**🔬 Thông số Dược liệu & Mục tiêu**")
            target_compound = st.text_input("Tên hoạt chất mục tiêu:", value="Nuciferine")
            raw_material_name = st.text_input("Tên nguyên liệu khô:", value="Lá sen khô")
            k_content = st.number_input(f"Hàm lượng {target_compound} trong nguyên liệu (mg/kg):", value=150.0, step=10.0, format="%.1f")
            target_yield_mg = st.number_input("Sản lượng hoạt chất mục tiêu $Y_{min}$ (mg):", value=500.0, step=50.0, format="%.1f")

        with col_in3:
            st.markdown("**🎛️ Giới hạn Quy mô Thiết bị**")
            scale_leaf = st.slider("Khoảng khối lượng mẻ chiết $m$ (kg):", 1, 100, (1, 50))
            vol_solvent = st.slider("Khoảng thể tích dung môi $v$ (Lít):", 10, 500, (10, 200))
            recovery_eff_pct = st.slider("Hiệu suất thu hồi chiết xuất $\eta$ (%):", 10.0, 100.0, 80.0, step=1.0)

        st.divider()

        # --- 3. THUẬT TOÁN TỐI ƯU HÓA PHI TUYẾN (SLSQP) ---
        st.subheader("🚀 2. Chạy Mô hình Tối ưu hóa Chi phí (SciPy - SLSQP)")

        if st.button("🔥 Kích hoạt Thuật toán Tối ưu hóa Kinh tế - Kỹ thuật", type="primary"):
            eta_decimal = recovery_eff_pct / 100.0  # Chuyển phần trăm về hệ số [0, 1]

            # Kiểm tra xem sản lượng mục tiêu có khả thi với quy mô tối đa không
            max_possible_yield = scale_leaf[1] * k_content * eta_decimal
            if max_possible_yield < target_yield_mg:
                st.error(f"⚠️ **Không thể tối ưu hóa (Miền khả thi rỗng):** Ở quy mô nguyên liệu tối đa ({scale_leaf[1]} kg), sản lượng thu hồi tối đa chỉ đạt **{max_possible_yield:.1f} mg**, nhỏ hơn mục tiêu **{target_yield_mg:.1f} mg**. Vui lòng tăng giới hạn $m_{max}$ hoặc giảm $Y_{min}$.")
            else:
                # 1. Định nghĩa Hàm mục tiêu chi phí C(m, v)
                def objective(x):
                    m, v = x
                    elec_kwh = v * 0.15
                    return (m * price_raw) + (v * price_solvent) + (elec_kwh * price_elec)

                # 2. Định nghĩa Ràng buộc bất đẳng thức: m * k * eta - Y_min >= 0
                constraints = {
                    'type': 'ineq',
                    'fun': lambda x: (x[0] * k_content * eta_decimal) - target_yield_mg
                }

                # 3. Giới hạn biến (Bounds)
                bounds = [scale_leaf, vol_solvent]

                # 4. Giá trị khởi tạo (Initial guess)
                x0 = [(scale_leaf[0] + scale_leaf[1]) / 2.0, (vol_solvent[0] + vol_solvent[1]) / 2.0]

                # 5. Giải bài toán với phương pháp SLSQP
                res = minimize(objective, x0=x0, method='SLSQP', bounds=bounds, constraints=constraints)

                if res.success:
                    opt_m, opt_v = res.x
                    opt_cost = res.fun
                    est_output_mg = opt_m * k_content * eta_decimal

                    cost_raw_val = opt_m * price_raw
                    cost_solvent_val = opt_v * price_solvent
                    cost_elec_val = (opt_v * 0.15) * price_elec
                    unit_cost_vnd_per_mg = opt_cost / est_output_mg if est_output_mg > 0 else 0

                    st.success("🎉 **Tối ưu hóa thành công!** Thuật toán SLSQP đã hội tụ về điểm nghiệm tối ưu toàn cục.")

                    # --- DASHBOARD CHỈ SỐ KẾT QUẢ ---
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Khối lượng {0} ($m^*$)".format(raw_material_name), f"{opt_m:.2f} kg")
                    m2.metric("Thể tích Dung môi ($v^*$)".format(""), f"{opt_v:.2f} Lít")
                    m3.metric("Tổng Chi phí Tối thiểu", f"{opt_cost:,.0f} VNĐ")
                    m4.metric(f"Chi phí Đơn vị ({target_compound})", f"{unit_cost_vnd_per_mg:,.1f} VNĐ/mg")

                    # --- BÓC TÁCH CẤU THÀNH CHI PHÍ ---
                    with st.expander("📊 Bóc tách chi tiết cấu thành chi phí kinh tế - kỹ thuật", expanded=True):
                        c1, c2, c3 = st.columns(3)
                        c1.metric("Chi phí Nguyên liệu", f"{cost_raw_val:,.0f} VNĐ", f"{(cost_raw_val/opt_cost)*100:.1f}% tổng")
                        c2.metric("Chi phí Dung môi", f"{cost_solvent_val:,.0f} VNĐ", f"{(cost_solvent_val/opt_cost)*100:.1f}% tổng")
                        c3.metric("Chi phí Điện năng", f"{cost_elec_val:,.0f} VNĐ", f"{(cost_elec_val/opt_cost)*100:.1f}% tổng")

                    # --- 4. ĐỒ THỊ VÀ TRỰC QUAN HÓA CAO CẤP ---
                    st.subheader("🌌 3. Biểu đồ Phân tích Cấu trúc Chi phí & Không gian Nghiệm Tối ưu")

                    col_chart1, col_chart2 = st.columns([1, 1])

                    with col_chart1:
                        # Biểu đồ Tròn Donut bóc tách chi phí
                        fig_pie = go.Figure(data=[go.Pie(
                            labels=[f'Nguyên liệu ({raw_material_name})', 'Dung môi chiết', 'Điện năng gia nhiệt/khuấy'],
                            values=[cost_raw_val, cost_solvent_val, cost_elec_val],
                            hole=.4,
                            marker_colors=['#2ecc71', '#3498db', '#e74c3c']
                        )])
                        fig_pie.update_layout(title_text="Cấu trúc Tỷ trọng Chi phí (%)", legend=dict(orientation="h", y=-0.1))
                        st.plotly_chart(fig_pie, use_container_width=True)

                    with col_chart2:
                        # Biểu đồ Không gian nghiệm Contour Plot
                        m_grid = np.linspace(scale_leaf[0], scale_leaf[1], 50)
                        v_grid = np.linspace(vol_solvent[0], vol_solvent[1], 50)
                        M, V = np.meshgrid(m_grid, v_grid)
                        Z_cost = (M * price_raw) + (V * price_solvent) + (V * 0.15 * price_elec)

                        fig_contour = go.Figure(data=go.Contour(
                            z=Z_cost, x=m_grid, y=v_grid,
                            colorscale='Viridis',
                            colorbar=dict(title='Chi phí (VNĐ)')
                        ))

                        # Vẽ đường ràng buộc sản lượng Y_min
                        req_m_line = target_yield_mg / (k_content * eta_decimal)
                        if scale_leaf[0] <= req_m_line <= scale_leaf[1]:
                            fig_contour.add_vline(x=req_m_line, line_dash="dash", line_color="red",
                                                   annotation_text=f"Ràng buộc $Y_{{min}}$ ({req_m_line:.1f}kg)")

                        # Đánh dấu điểm tối ưu
                        fig_contour.add_trace(go.Scatter(
                            x=[opt_m], y=[opt_v], mode='markers+text',
                            marker=dict(color='red', size=14, symbol='star'),
                            text=["ĐIỂM TỐI ƯU"], textposition="top center"
                        ))

                        fig_contour.update_layout(
                            title_text="Đường mức Chi phí & Vùng khả thi trong không gian (m, v)",
                            xaxis_title="Khối lượng Nguyên liệu m (kg)",
                            yaxis_title="Thể tích Dung môi v (Lít)"
                        )
                        st.plotly_chart(fig_contour, use_container_width=True)

                    # --- 5. PHÂN TÍCH CHUYÊN SÂU & ĐÁNH GIÁ ĐỘ NHẠY ---
                    st.subheader("💡 4. Đánh giá Chiến lược & Phân tích Độ nhạy Kinh tế")

                    # Phân tích độ nhạy (Sensitivity Analysis) khi biến động giá
                    raw_plus_20 = ((opt_m * price_raw * 1.2) + cost_solvent_val + cost_elec_val - opt_cost) / opt_cost * 100
                    solvent_plus_20 = (cost_raw_val + (cost_solvent_val * 1.2) + (cost_elec_val * 1.2) - opt_cost) / opt_cost * 100

                    st.info(f"""
                    **Báo cáo Đánh giá Tối ưu hóa Kinh tế cho {target_compound}:**
                    * **Cấu hình Vận hành Khuyên dùng:** Để đạt sản lượng hoạt chất mục tiêu **{target_yield_mg:.1f} mg** (thực tế thu được **{est_output_mg:.1f} mg**), mẻ chiết cần sử dụng đúng **{opt_m:.2f} kg** {raw_material_name} và **{opt_v:.2f} Lít** dung môi.
                    * **Bản chất Nghiệm Tối ưu:** Thuật toán tự động siết khối lượng nguyên liệu $m$ chạm đúng ngưỡng ràng buộc tối thiểu ($m^* = {opt_m:.2f}$ kg) và chọn thể tích dung môi $v$ ở mức thấp nhất trong khoảng cho phép ($v^* = {opt_v:.2f}$ Lít) để triệt tiêu chi phí điện năng và dung môi dư thừa.
                    
                    **📈 Báo cáo Phân tích Độ nhạy Thị trường (Sensitivity Analysis):**
                    * Nếu **giá nguyên liệu ({raw_material_name})** tăng 20%: Tổng chi phí sản xuất sẽ tăng thêm **+{raw_plus_20:.2f}%**.
                    * Nếu **giá dung môi** tăng 20%: Tổng chi phí sản xuất sẽ tăng thêm **+{solvent_plus_20:.2f}%**.
                    $\\Rightarrow$ *Khuyến nghị:* Chi phí sản xuất nhạy cảm nhất với yếu tố **{"Nguyên liệu đầu vào" if cost_raw_val > cost_solvent_val else "Dung môi & Năng lượng gia nhiệt"}**. Do đó, chiến lược thu mua và hoàn lưu (tái sử dụng) dung môi sẽ là chìa khóa quyết định giá thành thương mại.
                    """)

                    # --- 6. XUẤT BẢNG DỮ LIỆU ---
                    with st.expander("📋 Xem Bảng Tổng hợp Bóc tách Chi phí Chi tiết"):
                        df_summary = pd.DataFrame({
                            "Hạng mục Chi phí": [f"Nguyên liệu ({raw_material_name})", "Dung môi Chiết", "Điện năng Gia nhiệt/Khuấy", "TỔNG CỘNG"],
                            "Số lượng / Định mức": [f"{opt_m:.2f} kg", f"{opt_v:.2f} Lít", f"{opt_v*0.15:.2f} kWh", "-"],
                            "Đơn giá (VNĐ)": [f"{price_raw:,.0f} /kg", f"{price_solvent:,.0f} /Lít", f"{price_elec:,.0f} /kWh", "-"],
                            "Thành tiền (VNĐ)": [f"{cost_raw_val:,.0f}", f"{cost_solvent_val:,.0f}", f"{cost_elec_val:,.0f}", f"{opt_cost:,.0f}"],
                            "Tỷ trọng (%)": [f"{(cost_raw_val/opt_cost)*100:.1f}%", f"{(cost_solvent_val/opt_cost)*100:.1f}%", f"{(cost_elec_val/opt_cost)*100:.1f}%", "100.0%"]
                        })
                        st.dataframe(df_summary, use_container_width=True)
                else:
                    st.warning("⚠️ Thuật toán SLSQP không thể hội tụ. Vui lòng điều chỉnh lại khoảng giới hạn biến hoặc thay đổi giá trị khởi tạo.")

    except Exception as e:
        st.error(f"❌ Có lỗi xảy ra trong quá trình tính toán tối ưu hóa: {e}")
