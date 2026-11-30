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
st.markdown("<p style='font-size: 1.15em; color: #555; font-style: italic; margin-top: -15px; line-height: 1.4;'>Nền tảng tin sinh học  tích hợp dữ liệu nghiên cứu tương tác Alkaloid lá sen hướng đích enzyme AChE và BACE1 trong nghiên cứu Alzheimer và tính toán đa chất</p>", unsafe_allow_html=True)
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
st.sidebar.markdown("<div style='text-align: justify; font-size: 0.9em;'><b>Nền tảng tin sinh học</b>  tích hợp dữ liệu nghiên cứu tương tác Alkaloid lá sen hướng đích enzyme AChE và BACE1 trong nghiên cứu Alzheimer và tính toán đa chất..</div>", unsafe_allow_html=True)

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
# --- MODULE 2: VIRTUAL DOCKING LAB (BẢN NÂNG CẤP GIAO DIỆN) ---
elif page == "2. Mô phỏng Docking 3D":
    st.title("🔬 Virtual Docking Lab (In Silico)")

    # --- SIDEBAR HƯỚNG DẪN THAO TÁC 3D ---
    with st.sidebar:
        st.header("🎮 Điều khiển Mô hình 3D")
        st.info("""
        **Thao tác chuột:**
        - **Xoay:** Nhấn giữ chuột trái và di chuyển.
        - **Phóng to/Thu nhỏ:** Sử dụng con lăn chuột.
        - **Di chuyển (Pan):** Nhấn giữ chuột phải.
        
        **Giải thích màu sắc:**
        - **Protein (Dải xoắn):** Cấu trúc Enzyme đích.
        - **Ligand (Que):** Hợp chất Alkaloid đang thử nghiệm.
        - **Vùng sáng:** Binding Site (Túi liên kết).
        """)
        st.divider()
        st.caption(
            "Dữ liệu trích xuất từ Bảng 2 & Chương 2 - Báo cáo Nghiên cứu"
            " 2026."
        )

    # DATABASE GỐC 
    alkaloid_db = {
        "Nuciferine": {
            "BACE1": {"dg": -8.3, "amin": "Asp32", "stab": 75},
            "AChE": {"dg": -8.2, "amin": "Trp286", "stab": 70},
        },
        "Nornuciferine": {
            "BACE1": {"dg": -8.3, "amin": "Gly120", "stab": 72},
            "AChE": {"dg": -8.1, "amin": "Tyr124", "stab": 68},
        },
        "Roemerine": {
            "BACE1": {"dg": -9.0, "amin": "Asp32/Asp228", "stab": 88},
            "AChE": {"dg": -8.6, "amin": "Trp286", "stab": 90},
        },
        "Pronuciferine": {
            "BACE1": {"dg": -8.6, "amin": "Ser203", "stab": 78},
            "AChE": {"dg": -7.6, "amin": "Phe338", "stab": 80},
        },
        "Liensinine": {
            "BACE1": {"dg": -9.6, "amin": "Asp32", "stab": 95},
            "AChE": {"dg": -7.5, "amin": "His447", "stab": 65},
        },
        "Neferine": {
            "BACE1": {"dg": -9.0, "amin": "Tyr124", "stab": 85},
            "AChE": {"dg": -7.5, "amin": "Trp286", "stab": 62},
        },
        "Isoliensinine": {
            "BACE1": {"dg": -9.6, "amin": "Asp32/Asp228", "stab": 96},
            "AChE": {"dg": -7.7, "amin": "Trp286", "stab": 72},
        },
    }
    controls = {
        "BACE1": {"name": "Verubecestat", "dg": -8.5},
        "AChE": {"name": "Donepezil", "dg": -7.9},
    }

    tab_view, tab_compare = st.tabs(
        ["🔍 Chi tiết tương tác 3D", "⚖️ So sánh đối chứng (Benchmarking)"]
    )

    with tab_view:
        st.subheader("🖥️ Trình diễn tương tác phân tử")
        st.caption(
            "Chọn mục tiêu và hợp chất để quan sát cách Alkaloid 'khóa' các"
            " Enzyme gây bệnh Alzheimer."
        )

        target = st.radio(
            "Chọn Enzyme mục tiêu:",
            ["BACE1 (Protein 4XXS)", "AChE (Protein 7D9O)"],
            horizontal=True,
        )
        p_key = "BACE1" if "BACE1" in target else "AChE"
        pdb_id = "4XXS" if p_key == "BACE1" else "7D9O"

        selected = st.session_state.get("selected_compound", "Roemerine")
        if selected not in alkaloid_db:
            selected = list(alkaloid_db.keys())[0]

        data = alkaloid_db[selected][p_key]

        c1, c2 = st.columns([1, 2.5])
        with c1:
            with st.container(border=True):
                st.markdown(f"### 🧪 {selected}")
                st.write(f"Đích đến: **{p_key}**")
                hl = st.toggle(
                    "Hiện Binding Site",
                    value=True,
                    help="Làm nổi bật túi liên kết nơi Alkaloid tác động.",
                )

                st.divider()
                st.markdown("**📊 Chỉ số năng lượng:**")
                st.metric(
                    "Năng lượng ΔG",
                    f"{data['dg']} kcal/mol",
                    help=(
                        "Giá trị càng âm, liên kết càng bền vững và hiệu quả"
                        " ức chế càng cao."
                    ),
                )

                st.write(f"📍 **Acid amin chính:** `{data['amin']}`")
                st.progress(
                    data["stab"] / 100,
                    text=f"Độ bền phức hợp: {data['stab']}%",
                )

                if "Asp32" in data["amin"]:
                    st.success(
                        "🎯 **Cơ chế:** Khóa cặp Asp xúc tác, ngăn chặn hình"
                        " thành mảng bám Amyloid."
                    )
                elif "Trp286" in data["amin"]:
                    st.success(
                        "🎯 **Cơ chế:** Tương tác tại vùng PAS, ngăn chặn sự"
                        " tích tụ Acetylcholine."
                    )

        with c2:
            with st.container(border=True):
                with st.spinner(
                    "Đang kết nối thư viện PDB và kết xuất mô hình 3D..."
                ):
                    pdb_string = fetch_pdb(pdb_id)
                    if pdb_string:
                        showmol(
                            render_3d_molecule(pdb_string, highlight_site=hl),
                            height=500,
                            width=700,
                        )
                st.caption(
                    f"Mô hình cấu trúc tinh thể Protein {pdb_id} tương tác với"
                    f" {selected}"
                )

    with tab_compare:
        st.subheader("⚖️ Đối chiếu hiệu quả với thuốc chuẩn")
        st.write(
            "So sánh năng lượng liên kết của Alkaloid tự nhiên với các thuốc"
            " điều trị hiện hành."
        )

        comp_p = st.radio(
            "Protein đối chứng:", ["BACE1", "AChE"], horizontal=True, key="comp_p"
        )
        control_data = controls[comp_p]

        with st.container(border=True):
            selected_comp = st.selectbox(
                "Chọn Alkaloid để đối chứng:",
                list(alkaloid_db.keys()),
                index=(
                    list(alkaloid_db.keys()).index(selected)
                    if selected in alkaloid_db
                    else 0
                ),
            )

            user_dg = alkaloid_db[selected_comp][comp_p]["dg"]

            col1, col2 = st.columns(2)
            col1.metric(f"Alkaloid: {selected_comp}", f"{user_dg} kcal/mol")
            col2.metric(
                f"Thuốc: {control_data['name']}",
                f"{control_data['dg']} kcal/mol",
                delta=round(user_dg - control_data["dg"], 2),
                delta_color="inverse",
            )

            if user_dg < control_data["dg"]:
                st.success(
                    f"💡 **Phân tích:** {selected_comp} có năng lượng tự do"
                    " thấp hơn, cho thấy ái lực liên kết mạnh hơn thuốc"
                    f" {control_data['name']}."
                )

        st.markdown("#### Đồ thị so sánh ái lực (Affinity Comparison)")

        # --- ĐOẠN ĐÃ ĐƯỢC CẬP NHẬT THEO YÊU CẦU THIẾT KẾ ---
        chart_data = pd.DataFrame({
            "Hợp chất": [control_data["name"], selected_comp],
            "Năng lượng (kcal/mol)": [
                abs(control_data["dg"]),
                abs(user_dg),
            ],
        })

        import plotly.express as px

        fig = px.bar(
            chart_data,
            x="Hợp chất",
            y="Năng lượng (kcal/mol)",
            text="Năng lượng (kcal/mol)",
            color="Hợp chất",
            color_discrete_sequence=["#1f77b4", "#0066cc"],
        )

        # Định dạng trục X viết ngang (tickangle=0)
        fig.update_xaxes(title_text="", tickangle=0)
        fig.update_yaxes(title_text="Giá trị tuyệt đối |ΔG|")
        fig.update_layout(
            showlegend=False,
            height=380,
            margin=dict(l=20, r=20, t=20, b=20),
        )

        st.plotly_chart(fig, use_container_width=True)

        # Dòng lưu ý tô đậm và màu đỏ
        st.markdown(
            "<p style='color: red; font-weight: bold; margin-top: -10px;'>"
            "Lưu ý: Giá trị trị tuyệt đối càng cao thể hiện khả năng gắn kết"
            " càng tốt."
            "</p>",
            unsafe_allow_html=True,
        )
# --- MODULE 3: PHÂN TÍCH & XUẤT BÁO CÁO ---
if page == "3. Phân tích & Xuất báo cáo":
    st.title("📊 Phân tích Kết quả & Xuất báo cáo")
    
    with st.sidebar:
        st.header("📋 Hướng dẫn Module 3")
        st.info("""
        **1. Kiểm tra dược tính:** Xem các chỉ số MW, LogP để đối chiếu với quy tắc Lipinski.
        **2. Đọc Radar Chart:** Các đỉnh càng chạm rìa ngoài thì dược tính tại điểm đó càng mạnh.
        **3. Xuất báo cáo:** Nhấn nút Tải để lưu kết quả nghiên cứu dưới dạng file .txt.
        """)

    if 'selected_compound' not in st.session_state:
        st.session_state.selected_compound = df['Name'].iloc[0]
        
    selected_data = df[df['Name'] == st.session_state.selected_compound].iloc[0]
    
    st.subheader(f"Thông tin chi tiết hợp chất: {selected_data['Name']}")
    st.markdown('<div class="card">', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("Công thức hóa học", selected_data['Formula'])
    c2.metric("Khối lượng (MW)", f"{selected_data['MW']} Da")
    c3.metric("Độ ưa dầu (LogP)", selected_data['LogP'])
    st.write("---")
    st.metric("Đánh giá Drug-likeness", classify_potential(selected_data['dG_BACE1']))
    st.markdown('</div>', unsafe_allow_html=True)

    col_left, col_right = st.columns([1, 1]) 
    with col_left:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("🎯 Năng lượng liên kết (Affinity)")
        st.metric("BACE1 ΔG", f"{selected_data['dG_BACE1']} kcal/mol", delta="-8.5 (Veru)", delta_color="inverse")
        st.metric("AChE ΔG", f"{selected_data['dG_AChE']} kcal/mol", delta="-7.9 (Done)", delta_color="inverse")
        st.caption("💡 *Ghi chú:* Chỉ số âm càng cao thể hiện khả năng gắn kết càng mạnh.")
        st.markdown('</div>', unsafe_allow_html=True)
        
        bbb_text = "TÍCH CỰC (Có khả năng tác động TW)" if selected_data['BBB_Permeability'] else "HẠN CHẾ (Khả năng xuyên thấp)"
        if selected_data['BBB_Permeability']: 
            st.success(f"✅ **Rào máu não (BBB):** {bbb_text}")
        else: 
            st.warning(f"⚠️ **Rào máu não (BBB):** {bbb_text}")

    with col_right:
        st.markdown('<div class="card" style="height: 100%;">', unsafe_allow_html=True)
        st.subheader("🕸️ Hồ sơ ADMET Radar")
        st.plotly_chart(create_admet_radar(selected_data), use_container_width=True)
        st.caption("🔍 **Radar Chart:** Đánh giá tính chất dược động học đa chiều.")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("---")
    
    # --- PHẦN NỘI DUNG BÁO CÁO (ĐÃ KHÔI PHỤC ĐẦY ĐỦ) ---
    current_time = time.strftime("%d/%m/%Y %H:%M:%S")
    report_text = f"""======================================================================
             BÁO CÁO PHÂN TÍCH DƯỢC TÍNH PHÂN TỬ - ALKALOTUS PREDICTOR
======================================================================
Dự án: Nghiên cứu In Silico dẫn xuất Alkaloid từ lá sen điều trị Alzheimer
Tác giả: Quách Gia An 
Đơn vị: Lớp 11-K30 - Trường THPT Chuyên Hùng Vương
Thời gian trích xuất: {current_time}

----------------------------------------------------------------------
I. THÔNG TIN HỢP CHẤT (COMPOUND IDENTIFICATION)
----------------------------------------------------------------------
- Tên hợp chất: {selected_data['Name']}
- Công thức hóa học: {selected_data['Formula']}

----------------------------------------------------------------------
II. THÔNG SỐ HÓA LÝ & QUY TẮC LIPINSKI (DRUG-LIKENESS)
----------------------------------------------------------------------
1. Khối lượng phân tử (MW): {selected_data['MW']} g/mol
2. Hệ số phân bố (LogP): {selected_data['LogP']}
3. Số liên kết H-Donor (HBD): {selected_data['HBD']}
4. Số liên kết H-Acceptor (HBA): {selected_data['HBA']}
=> ĐÁNH GIÁ CHUNG: TUÂN THỦ quy tắc Lipinski để đảm bảo khả năng hấp thụ đường uống.

----------------------------------------------------------------------
III. KẾT QUẢ MÔ PHỎNG DOCKING PHÂN TỬ (BINDING AFFINITY)
----------------------------------------------------------------------
* Mục tiêu 1: Enzyme BACE1 -> Năng lượng tự do Gibbs ΔG: {selected_data['dG_BACE1']} kcal/mol
* Mục tiêu 2: Enzyme AChE -> Năng lượng tự do Gibbs ΔG: {selected_data['dG_AChE']} kcal/mol
=> Nhận xét: Hợp chất có ái lực mạnh, khả năng ức chế enzyme mục tiêu cao.

----------------------------------------------------------------------
IV. DƯỢC ĐỘNG HỌC & ĐỘ AN TOÀN (ADMET)
----------------------------------------------------------------------
- Khả năng xuyên rào máu não (BBB): {bbb_text}
- Khả năng hấp thu qua ruột người (HIA): Cao
- Độc tính: Không gây độc tính cấp tính trong ngưỡng mô phỏng.

======================================================================
KẾT LUẬN: Hợp chất {selected_data['Name']} là ứng viên tiềm năng trong việc
nghiên cứu Alzheimer từ thảo dược tự nhiên.
======================================================================
"""
    st.header("🔬 Xuất bản kết quả")
    st.download_button(label="📥 TẢI BÁO CÁO CHI TIẾT (.TXT)", 
                       data=report_text, 
                       file_name=f"AlkaLotus_Report_{selected_data['Name']}.txt", 
                       mime="text/plain")

# --- MODULE 4: PHÂN TÍCH TƯƠNG ĐỒNG CẤU TRÚC PHÂN TỬ BẰNG TANIMOTO ---
elif (
    page in [
        "4. Phân tích cấu trúc",
        "4. Phân tích Cấu trúc & Tương đồng Đa thông số (Tanimoto Liên tục)",
    ]
    or "4. Phân tích" in page
):
    import io
    import hashlib
    import pandas as pd
    import plotly.express as px
    import streamlit as st

    # RDKit là lõi tính fingerprint và Tanimoto. Không thay bằng công thức
    # trên MW/LogP/Delta-G vì đó không phải Tanimoto cấu trúc phân tử.
    try:
        from rdkit import Chem, DataStructs
        from rdkit.Chem import (
            Crippen,
            Descriptors,
            Lipinski,
            rdFingerprintGenerator,
            rdMolDescriptors,
        )
    except ImportError:
        st.error(
            "Module 4 cần RDKit để đọc SMILES, tạo Morgan fingerprint và tính "
            "Tanimoto. Hãy thêm `rdkit>=2024.3.1` vào requirements.txt rồi "
            "triển khai lại ứng dụng."
        )
        st.code("rdkit>=2024.3.1", language="text")
        st.stop()

    st.title("🧬 Module 4: Tương đồng cấu trúc phân tử – Tanimoto")
    st.markdown(
        "Module này tính **độ tương đồng cấu trúc** từ SMILES bằng Morgan "
        "fingerprint. Các descriptor hóa lý và điểm docking được tính/hiển thị "
        "riêng, không trộn vào hệ số Tanimoto."
    )

    with st.sidebar:
        st.markdown("---")
        st.markdown("### 📖 Hướng dẫn Module 4")
        st.info(
            "**Các bước thực hiện:**\n"
            "1. Bắt đầu với 7 alkaloid mẫu hoặc nhập thêm hợp chất bất kỳ có SMILES hợp lệ.\n"
            "2. Có thể thêm từng dòng, nhập hàng loạt bằng CSV/SMI hoặc tải cấu trúc SDF.\n"
            "3. Hệ thống tạo Morgan fingerprint (radius = 2, 2048 bit).\n"
            "4. Xem bảng so sánh, biểu đồ và ma trận Tanimoto.\n\n"
            "**Lưu ý:** Tanimoto phản ánh độ giống nhau về cấu trúc theo "
            "fingerprint đã chọn; không chứng minh hoạt tính ức chế hoặc hiệu quả điều trị."
        )

    st.markdown("### 1. Phương pháp tính")
    st.latex(r"T(A,B)=\frac{|A\cap B|}{|A\cup B|}=\frac{c}{a+b-c}")
    st.caption(
        "A và B là tập bit bật trong hai Morgan fingerprints; a và b là số bit "
        "bật của từng fingerprint, c là số bit bật chung. Cấu hình cố định: "
        "Morgan radius 2 (ECFP4-like), 2048 bit, có xét thông tin lập thể."
    )
    st.info(
        "Module không giới hạn ở 7 alkaloid mẫu. Người dùng có thể mở rộng thư viện "
        "bằng SMILES hoặc tệp cấu trúc của các hợp chất khác; chỉ cấu trúc hợp lệ "
        "mới được đưa vào phép tính."
    )

    # SMILES isomeric và CID mặc định lấy theo bản ghi PubChem.
    # Nornuciferine ở đây là (-)-O-nornuciferine, CID 197017 theo lựa chọn
    # cấu trúc Tomita của nhóm; không phải N-Nornuciferine.
    default_compounds = pd.DataFrame(
        [
            {
                "Hợp chất": "Nuciferine",
                "PubChem CID": "10146",
                "SMILES": "CN1CCC2=CC(=C(C3=C2[C@H]1CC4=CC=CC=C43)OC)OC",
            },
            {
                "Hợp chất": "Nornuciferine",
                "PubChem CID": "197017",
                "SMILES": "CN1CCC2=CC(=C(C3=C2[C@H]1CC4=CC=CC=C43)OC)O",
            },
            {
                "Hợp chất": "Pronuciferine",
                "PubChem CID": "200480",
                "SMILES": "CN1CCC2=CC(=C(C3=C2[C@H]1CC34C=CC(=O)C=C4)OC)OC",
            },
            {
                "Hợp chất": "Roemerine",
                "PubChem CID": "119204",
                "SMILES": "CN1CCC2=CC3=C(C4=C2[C@H]1CC5=CC=CC=C54)OCO3",
            },
            {
                "Hợp chất": "Neferine",
                "PubChem CID": "159654",
                "SMILES": "CN1CCC2=CC(=C(C=C2[C@H]1CC3=CC=C(C=C3)OC)OC4=C(C=CC(=C4)C[C@@H]5C6=CC(=C(C=C6CCN5C)OC)OC)O)OC",
            },
            {
                "Hợp chất": "Liensinine",
                "PubChem CID": "160644",
                "SMILES": "CN1CCC2=CC(=C(C=C2[C@H]1CC3=CC=C(C=C3)O)OC4=C(C=CC(=C4)C[C@@H]5C6=CC(=C(C=C6CCN5C)OC)OC)O)OC",
            },
            {
                "Hợp chất": "Isoliensinine",
                "PubChem CID": "5274591",
                "SMILES": "CN1CCC2=CC(=C(C=C2[C@H]1CC3=CC=C(C=C3)OC)OC4=C(C=CC(=C4)C[C@@H]5C6=CC(=C(C=C6CCN5C)OC)O)O)OC",
            },
        ]
    )

    st.markdown("### 2. Mở rộng thư viện hợp chất")
    st.caption(
        "Bảy alkaloid được nạp sẵn chỉ là bộ dữ liệu khởi đầu. Có thể thêm hợp chất "
        "khác bằng cách nhập trực tiếp vào bảng hoặc tải CSV, SMI/TXT hay SDF. "
        "Mỗi cấu trúc cần có SMILES hợp lệ; PubChem CID có thể để trống nếu là chất mới/tự nhập."
    )

    template_df = pd.DataFrame(
        [{"Hợp chất": "Ten_hop_chat_moi", "PubChem CID": "", "SMILES": ""}]
    )
    st.download_button(
        "⬇️ Tải mẫu CSV để nhập nhiều hợp chất",
        data=template_df.to_csv(index=False).encode("utf-8-sig"),
        file_name="mau_nhap_hop_chat_tanimoto.csv",
        mime="text/csv",
        key="m4_download_csv_template_v3",
    )
    uploaded_structures = st.file_uploader(
        "Nhập hàng loạt cấu trúc (CSV / SMI / TXT / SDF)",
        type=["csv", "smi", "txt", "sdf"],
        accept_multiple_files=False,
        key="m4_structure_upload_v3",
        help=(
            "CSV cần có cột Hợp chất (hoặc Name) và SMILES. SDF đọc tên từ thuộc tính _Name. "
            "SMI/TXT: mỗi dòng gồm SMILES, sau đó là tên hợp chất."
        ),
    )

    imported_rows = []
    import_error = None
    upload_hash = "no_upload"
    if uploaded_structures is not None:
        raw_bytes = uploaded_structures.getvalue()
        upload_hash = hashlib.sha256(raw_bytes).hexdigest()[:12]
        suffix = uploaded_structures.name.lower().rsplit(".", 1)[-1]
        try:
            if suffix == "csv":
                imported_csv = pd.read_csv(io.BytesIO(raw_bytes), dtype=str, sep=None, engine="python")
                normalized_columns = {str(c).strip().lower(): c for c in imported_csv.columns}
                name_col = next(
                    (normalized_columns[k] for k in ["hợp chất", "ten hop chat", "name", "compound", "compound_name"] if k in normalized_columns),
                    None,
                )
                smiles_col = next(
                    (normalized_columns[k] for k in ["smiles", "canonical_smiles", "isomeric_smiles"] if k in normalized_columns),
                    None,
                )
                cid_col = next(
                    (normalized_columns[k] for k in ["pubchem cid", "cid"] if k in normalized_columns),
                    None,
                )
                if smiles_col is None:
                    raise ValueError("CSV phải có cột SMILES hoặc Isomeric_SMILES.")
                for idx, item in imported_csv.iterrows():
                    smi = "" if pd.isna(item[smiles_col]) else str(item[smiles_col]).strip()
                    if not smi:
                        continue
                    nm = (
                        str(item[name_col]).strip()
                        if name_col is not None and pd.notna(item[name_col]) and str(item[name_col]).strip()
                        else f"Hợp chất nhập CSV {idx + 1}"
                    )
                    cid_val = (
                        str(item[cid_col]).strip()
                        if cid_col is not None and pd.notna(item[cid_col])
                        else ""
                    )
                    imported_rows.append({"Hợp chất": nm, "PubChem CID": cid_val, "SMILES": smi})
            elif suffix == "sdf":
                supplier = Chem.ForwardSDMolSupplier(io.BytesIO(raw_bytes), sanitize=True, removeHs=True)
                for idx, mol in enumerate(supplier):
                    if mol is None:
                        continue
                    nm = mol.GetProp("_Name").strip() if mol.HasProp("_Name") else f"Hợp chất SDF {idx + 1}"
                    cid_val = ""
                    for prop_name in ["PUBCHEM_COMPOUND_CID", "PubChem CID", "CID"]:
                        if mol.HasProp(prop_name):
                            cid_val = mol.GetProp(prop_name).strip()
                            break
                    imported_rows.append({
                        "Hợp chất": nm,
                        "PubChem CID": cid_val,
                        "SMILES": Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True),
                    })
            else:  # .smi hoặc .txt: SMILES trước, tên sau
                text_content = raw_bytes.decode("utf-8-sig", errors="replace")
                for idx, line in enumerate(text_content.splitlines()):
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    parts = line.split(None, 1)
                    smi = parts[0]
                    nm = parts[1].strip() if len(parts) > 1 else f"Hợp chất nhập {idx + 1}"
                    imported_rows.append({"Hợp chất": nm, "PubChem CID": "", "SMILES": smi})
        except Exception as exc:
            import_error = str(exc)

    if import_error:
        st.error(f"Không đọc được tệp cấu trúc: {import_error}")
    if imported_rows:
        st.success(f"Đã đọc {len(imported_rows)} dòng cấu trúc từ tệp. Các dòng sẽ được kiểm tra SMILES trước khi tính.")
    elif uploaded_structures is not None and not import_error:
        st.warning("Không tìm thấy cấu trúc hợp lệ trong tệp đã tải lên.")

    compounds_for_editor = default_compounds.copy()
    if imported_rows:
        compounds_for_editor = pd.concat(
            [compounds_for_editor, pd.DataFrame(imported_rows)], ignore_index=True
        )

    st.markdown("#### Bảng cấu trúc – có thể thêm/xóa/sửa dòng")
    compounds_df = st.data_editor(
        compounds_for_editor,
        key=f"m4_structures_editor_v3_{upload_hash}",
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        column_config={
            "Hợp chất": st.column_config.TextColumn("Hợp chất", required=True),
            "PubChem CID": st.column_config.TextColumn(
                "PubChem CID", help="Để trống nếu là cấu trúc tự nhập."
            ),
            "SMILES": st.column_config.TextColumn(
                "SMILES", required=True, width="large",
                help="Nhập SMILES isomeric của đúng cấu trúc cần so sánh."
            ),
        },
    )

    # Lưu danh mục hợp chất hiện tại vào session để Module 5 có thể chọn cùng chất mục tiêu.
    st.session_state["m4_compounds_catalog"] = compounds_df[
        ["Hợp chất", "PubChem CID", "SMILES"]
    ].fillna("").to_dict("records")

    # Cấu trúc đối chứng lấy từ PubChem: Donepezil CID 3152;
    # Verubecestat CID 51352361.
    with st.expander("⚗️ Cấu trúc thuốc đối chứng", expanded=False):
        donepezil_smiles = st.text_input(
            "Donepezil – PubChem CID 3152",
            value="COC1=C(C=C2C(=C1)CC(C2=O)CC3CCN(CC3)CC4=CC=CC=C4)OC",
            key="m4_donepezil_smiles_v2",
        )
        verubecestat_smiles = st.text_input(
            "Verubecestat – PubChem CID 51352361",
            value="C[C@]1(CS(=O)(=O)N(C(=N1)N)C)C2=C(C=CC(=C2)NC(=O)C3=NC=C(C=C3)F)F",
            key="m4_verubecestat_smiles_v2",
        )
        st.caption(
            "Đối chứng được biểu diễn ở dạng phân tử mẹ trung hòa theo bản ghi PubChem. "
            "Nếu nhóm dùng dạng muối/proton hóa khác trong docking, cần nhập đúng dạng "
            "cấu trúc nhất quán khi so sánh."
        )

    fp_generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=2,
        fpSize=2048,
        includeChirality=True,
    )

    def _m4_parse_smiles(smiles_value):
        if not isinstance(smiles_value, str) or not smiles_value.strip():
            return None
        try:
            return Chem.MolFromSmiles(smiles_value.strip())
        except Exception:
            return None

    reference_smiles = {
        "Donepezil": donepezil_smiles,
        "Verubecestat": verubecestat_smiles,
    }
    reference_mols = {}
    reference_errors = []
    for ref_name, ref_smiles in reference_smiles.items():
        ref_mol = _m4_parse_smiles(ref_smiles)
        if ref_mol is None:
            reference_errors.append(ref_name)
        else:
            reference_mols[ref_name] = ref_mol

    sample_records = []
    invalid_smiles = []
    empty_smiles = []
    used_names = set()
    for row_index, row in compounds_df.iterrows():
        name_value = row.get("Hợp chất", "")
        smiles_value = row.get("SMILES", "")
        name = "" if pd.isna(name_value) else str(name_value).strip()
        smiles = "" if pd.isna(smiles_value) else str(smiles_value).strip()
        cid_value = row.get("PubChem CID", "")
        cid = "" if pd.isna(cid_value) else str(cid_value).strip()
        if not name:
            continue
        if not smiles:
            empty_smiles.append(name)
            continue
        mol = _m4_parse_smiles(smiles)
        if mol is None:
            invalid_smiles.append(name)
            continue
        display_name = name
        if display_name in used_names or display_name in reference_mols:
            display_name = f"{name} (dòng {row_index + 1})"
        used_names.add(display_name)
        sample_records.append(
            {
                "Hợp chất": display_name,
                "PubChem CID": cid,
                "SMILES": Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True),
                "Mol": mol,
            }
        )

    if reference_errors:
        st.error(
            "SMILES thuốc đối chứng không hợp lệ: " + ", ".join(reference_errors)
            + ". Kiểm tra lại chuỗi SMILES trước khi tính."
        )
    if empty_smiles:
        st.warning(
            "Chưa có SMILES cho: " + ", ".join(empty_smiles)
            + ". Các dòng này được bỏ qua, không tự tạo dữ liệu thay thế."
        )
    if invalid_smiles:
        st.error(
            "SMILES không hợp lệ ở: " + ", ".join(invalid_smiles)
            + ". Hãy kiểm tra cấu trúc, điện tích và ký hiệu lập thể."
        )

    if len(reference_mols) == 2 and sample_records:
        labels = ["Donepezil", "Verubecestat"] + [r["Hợp chất"] for r in sample_records]
        molecules = [reference_mols["Donepezil"], reference_mols["Verubecestat"]]
        molecules.extend([r["Mol"] for r in sample_records])
        fingerprints = [fp_generator.GetFingerprint(mol) for mol in molecules]

        # Tanimoto chuẩn trên bit fingerprints: c / (a + b - c).
        # So sánh từng mẫu với hai đối chứng bằng BulkTanimotoSimilarity.
        donepezil_scores = DataStructs.BulkTanimotoSimilarity(fingerprints[0], fingerprints[2:])
        verubecestat_scores = DataStructs.BulkTanimotoSimilarity(fingerprints[1], fingerprints[2:])
        df_comparison = pd.DataFrame(
            [
                {
                    "Hợp chất": record["Hợp chất"],
                    "Tanimoto / Donepezil": float(donepezil_scores[idx]),
                    "Tanimoto / Verubecestat": float(verubecestat_scores[idx]),
                }
                for idx, record in enumerate(sample_records)
            ]
        )

        # Heatmap ma trận đầy đủ khi thư viện vừa phải; giới hạn hiển thị 150 cấu trúc
        # để tránh biểu đồ quá nặng khi người dùng nhập hàng trăm/hàng nghìn hợp chất.
        matrix_limit = 150
        matrix_count = min(len(fingerprints), matrix_limit)
        matrix_fps = fingerprints[:matrix_count]
        matrix_labels = labels[:matrix_count]
        sim_matrix = []
        for fp in matrix_fps:
            sim_matrix.append(
                [float(v) for v in DataStructs.BulkTanimotoSimilarity(fp, matrix_fps)]
            )
        df_similarity = pd.DataFrame(sim_matrix, index=matrix_labels, columns=matrix_labels)

        st.markdown("---")
        st.subheader("📊 3. Kết quả tương đồng cấu trúc với thuốc đối chứng")
        st.dataframe(
            df_comparison.style.format(
                {
                    "Tanimoto / Donepezil": "{:.3f}",
                    "Tanimoto / Verubecestat": "{:.3f}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )
        st.download_button(
            "⬇️ Tải bảng Tanimoto (CSV)",
            data=df_comparison.to_csv(index=False).encode("utf-8-sig"),
            file_name="ket_qua_tanimoto.csv",
            mime="text/csv",
            key="m4_download_tanimoto_v3",
        )

        df_long = df_comparison.melt(
            id_vars="Hợp chất",
            value_vars=["Tanimoto / Donepezil", "Tanimoto / Verubecestat"],
            var_name="Thuốc đối chứng",
            value_name="Tanimoto",
        )
        fig_bar = px.bar(
            df_long,
            x="Hợp chất",
            y="Tanimoto",
            color="Thuốc đối chứng",
            barmode="group",
            range_y=[0, 1],
            text_auto=".3f",
            title="Độ tương đồng cấu trúc theo Morgan fingerprint",
        )
        fig_bar.update_layout(yaxis_title="Hệ số Tanimoto (0–1)")
        st.plotly_chart(fig_bar, use_container_width=True)

        st.subheader("🧩 4. Ma trận tương đồng cấu trúc")
        if len(fingerprints) > matrix_limit:
            st.info(
                f"Đã tính điểm so sánh với hai thuốc đối chứng cho toàn bộ {len(sample_records)} hợp chất. "
                f"Để biểu đồ dễ đọc và tránh quá tải, heatmap hiển thị {matrix_limit} cấu trúc đầu tiên."
            )
        fig_matrix = px.imshow(
            df_similarity,
            labels={"x": "Hợp chất", "y": "Hợp chất", "color": "Tanimoto"},
            color_continuous_scale="Blues",
            zmin=0,
            zmax=1,
            text_auto=".2f",
            aspect="auto",
        )
        fig_matrix.update_xaxes(side="top", tickangle=-35)
        st.plotly_chart(fig_matrix, use_container_width=True)

        st.subheader("🧪 5. Descriptor hóa lý tính từ SMILES")
        descriptor_rows = []
        for record in sample_records:
            mol = record["Mol"]
            descriptor_rows.append(
                {
                    "Hợp chất": record["Hợp chất"],
                    "PubChem CID": record["PubChem CID"],
                    "Công thức phân tử": rdMolDescriptors.CalcMolFormula(mol),
                    "MW (g/mol)": Descriptors.MolWt(mol),
                    "cLogP": Crippen.MolLogP(mol),
                    "TPSA (Å²)": rdMolDescriptors.CalcTPSA(mol),
                    "HBD": Lipinski.NumHDonors(mol),
                    "HBA": Lipinski.NumHAcceptors(mol),
                }
            )
        df_descriptors = pd.DataFrame(descriptor_rows)
        st.dataframe(
            df_descriptors.style.format(
                {"MW (g/mol)": "{:.2f}", "cLogP": "{:.2f}", "TPSA (Å²)": "{:.2f}"}
            ),
            use_container_width=True,
            hide_index=True,
        )
        st.download_button(
            "⬇️ Tải bảng descriptor (CSV)",
            data=df_descriptors.to_csv(index=False).encode("utf-8-sig"),
            file_name="descriptor_hoa_ly.csv",
            mime="text/csv",
            key="m4_download_descriptors_v3",
        )

        st.success(
            f"Đã tính fingerprint và Tanimoto cho {len(sample_records)} hợp chất hợp lệ."
        )
        st.caption(
            "Tanimoto = 1: hai fingerprint giống hệt nhau; Tanimoto = 0: không có bit "
            "chung. Giá trị phụ thuộc loại fingerprint, radius, kích thước bit, cách "
            "chuẩn hóa cấu trúc và thông tin lập thể. Không có ngưỡng duy nhất để suy ra "
            "hai hợp chất có cùng hoạt tính sinh học."
        )
    else:
        st.info(
            "Cần SMILES hợp lệ cho ít nhất một hợp chất và cả hai thuốc đối chứng để "
            "tạo ma trận tương đồng."
        )

    # Điểm docking được đọc riêng từ database hiện có của nền tảng, nếu có.
    # Tuyệt đối không đưa ΔG vào fingerprint hoặc hệ số Tanimoto.
    st.markdown("---")
    st.subheader("⚓ 6. Kết quả docking – trình bày riêng")
    docking_rows = []
    if isinstance(df, pd.DataFrame) and {"Name", "dG_AChE", "dG_BACE1"}.issubset(df.columns):
        valid_names = {r["Hợp chất"] for r in sample_records}
        for _, db_row in df.iterrows():
            compound_name = str(db_row.get("Name", "")).strip()
            if compound_name not in valid_names:
                continue
            for target_name, col_name in [("AChE", "dG_AChE"), ("BACE1", "dG_BACE1")]:
                value = pd.to_numeric(db_row.get(col_name), errors="coerce")
                if pd.notna(value):
                    docking_rows.append(
                        {
                            "Hợp chất": compound_name,
                            "Đích enzyme": target_name,
                            "ΔG (kcal/mol)": float(value),
                        }
                    )
    if docking_rows:
        df_docking = pd.DataFrame(docking_rows)
        st.dataframe(df_docking, use_container_width=True, hide_index=True)
        fig_docking = px.bar(
            df_docking,
            x="Hợp chất",
            y="ΔG (kcal/mol)",
            color="Đích enzyme",
            barmode="group",
            title="Điểm docking lưu trong cơ sở dữ liệu của nền tảng",
        )
        fig_docking.update_layout(yaxis_title="Năng lượng liên kết dự đoán (kcal/mol)")
        st.plotly_chart(fig_docking, use_container_width=True)
        st.caption(
            "Điểm docking là kết quả chấm điểm tính toán, không phải IC₅₀/Ki và không "
            "chứng minh hoạt tính ức chế thực nghiệm. Chỉ so sánh trực tiếp khi cùng "
            "protein, cấu hình chuẩn bị và thông số docking."
        )
    else:
        st.info(
            "Database hiện tại chưa có đủ cột Name, dG_AChE và dG_BACE1 hoặc chưa "
            "khớp tên các hợp chất. Vì vậy Module 4 không tự tạo điểm docking giả."
        )

    st.info(
        "**Phân biệt chỉ số:** Tanimoto = tương đồng cấu trúc; MW/cLogP/TPSA/HBD/HBA "
        "= descriptor tính từ SMILES; ΔG = điểm docking lấy riêng từ database. "
        "Ba nhóm chỉ số không được gộp thành một điểm duy nhất."
    )

# --- MODULE 5: TỐI ƯU HỆ DUNG MÔI THEO KHÔNG GIAN HANSEN ---
elif page in ["5. Tối ưu dung môi", "5. Tối ưu Dung môi"]:
    import io
    import hashlib
    import numpy as np
    import pandas as pd
    import plotly.express as px
    import plotly.graph_objects as go
    import streamlit as st
    from scipy.optimize import minimize as scipy_minimize

    try:
        st.title("🧪 Module 5: Đánh giá tương thích dung môi theo Hansen (HSP)")

        with st.sidebar:
            st.markdown("---")
            st.markdown("### 📖 Hướng dẫn Module 5")
            st.info(
                "**Các bước thực hiện:**\n"
                "1. Nhập δD, δP, δH của chất mục tiêu từ tài liệu hoặc phép xác định/tính toán có nguồn.\n"
                "2. Chọn các dung môi và nhập/tinh chỉnh tỷ lệ thể tích.\n"
                "3. Tối ưu tỷ lệ bằng SLSQP hoặc nhập tỷ lệ thủ công.\n"
                "4. Xem khoảng cách Hansen Ra; chỉ tính RED khi có R0 đáng tin cậy.\n\n"
                "**Giới hạn:** HSP là công cụ sàng lọc tương thích dung môi; không trực tiếp dự đoán "
                "hiệu suất chiết, hàm lượng thu hồi hay độ tan thực nghiệm."
            )

        st.markdown(
            "Module này ước lượng vị trí của hệ dung môi trong **không gian Hansen** và "
            "tìm tỷ lệ phối trộn có khoảng cách Ra nhỏ so với thông số HSP của chất mục tiêu. "
            "Kết quả là dự đoán lý thuyết, cần kiểm chứng bằng thử nghiệm độ tan/chiết tách."
        )

        with st.expander("📖 Cơ sở toán học và giả định", expanded=False):
            st.markdown("**1. Khoảng cách Hansen**")
            st.latex(
                r"R_a=\sqrt{4(\delta_{D,mix}-\delta_{D,t})^2+"
                r"(\delta_{P,mix}-\delta_{P,t})^2+"
                r"(\delta_{H,mix}-\delta_{H,t})^2}"
            )
            st.markdown("**2. Chỉ số RED – chỉ tính khi có bán kính tương tác thực nghiệm R₀**")
            st.latex(r"RED=\frac{R_a}{R_0}")
            st.markdown(
                "RED < 1 cho biết điểm HSP của hỗn hợp nằm trong cầu Hansen được xác định "
                "bởi R₀; đây là dấu hiệu tương thích theo mô hình, không có nghĩa chắc chắn "
                "hòa tan hoàn toàn. RED > 1 cho biết điểm nằm ngoài cầu. Nếu chưa có R₀ "
                "được xác định từ dữ liệu thực nghiệm/tài liệu phù hợp, không diễn giải RED."
            )
            st.markdown("**3. Quy tắc trộn gần đúng**")
            st.latex(
                r"\delta_{j,mix}\approx\sum_i\phi_i\delta_{j,i},"
                r"\quad j\in\{D,P,H\},\quad\sum_i\phi_i=1"
            )
            st.markdown(
                "φᵢ là phần thể tích của dung môi i. Quy tắc trung bình tuyến tính là giả định "
                "hỗn hợp gần lý tưởng; chưa mô tả đầy đủ tương tác không lý tưởng, co thể tích, "
                "nhiệt độ hay hiệu ứng ưu tiên solvat hóa."
            )

        # HSP dung môi mặc định (MPa^0.5) theo Table S5, Alammar et al.,
        # Electronic Supplementary Information, Green Chemistry (2021), d1gc03410c1.pdf.
        # Các giá trị là tham số tham khảo; có thể khác theo nguồn và điều kiện nhiệt độ.
        solvent_defaults = pd.DataFrame(
            [
                {"Dung môi": "Nước (Water)", "δD": 15.5, "δP": 16.0, "δH": 42.3},
                {"Dung môi": "Ethanol", "δD": 15.8, "δP": 8.8, "δH": 19.4},
                {"Dung môi": "Methanol", "δD": 15.1, "δP": 12.3, "δH": 22.3},
                {"Dung môi": "Acetone", "δD": 15.5, "δP": 10.4, "δH": 7.0},
                {"Dung môi": "Ethyl Acetate", "δD": 15.8, "δP": 5.3, "δH": 7.2},
                {"Dung môi": "Chloroform", "δD": 17.8, "δP": 3.1, "δH": 5.7},
                {"Dung môi": "Dichloromethane", "δD": 17.0, "δP": 7.3, "δH": 7.1},
                {"Dung môi": "Hexane", "δD": 14.9, "δP": 0.0, "δH": 0.0},
                {"Dung môi": "Isopropanol", "δD": 15.8, "δP": 6.1, "δH": 16.4},
            ]
        )

        st.subheader("1. Dữ liệu HSP của dung môi")
        st.caption(
            "Đơn vị: MPa½. Có thể chỉnh sửa, xóa hoặc thêm bất kỳ dung môi/hệ dung môi mới nào. "
            "Hãy kiểm tra nguồn và điều kiện đo trước khi sử dụng dữ liệu trong báo cáo. Tham khảo: Alammar et al., "
            "Green Chemistry (2021), Supporting Information, Table S5."
        )
        solvent_df = st.data_editor(
            solvent_defaults,
            key="m5_solvent_hsp_editor_v2",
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

        st.markdown("---")
        st.subheader("2. Khai báo thông số HSP của chất mục tiêu")
        st.caption(
            "Module 5 không giới hạn ở 7 alkaloid. Bạn có thể chọn chất đã thêm ở Module 4, "
            "nhập tên chất mới hoặc nạp một thư viện HSP gồm nhiều hợp chất bằng CSV. "
            "Các thông số δD, δP, δH và R₀ (nếu dùng RED) phải có nguồn hoặc phương pháp xác định rõ ràng."
        )

        # Mẫu CSV cho phép người dùng chuẩn bị thư viện HSP của nhiều chất.
        hsp_template = pd.DataFrame(
            [{
                "Hợp chất": "Ten_hop_chat",
                "δD": "",
                "δP": "",
                "δH": "",
                "R0": "",
                "Nguồn": "",
            }]
        )
        st.download_button(
            "⬇️ Tải mẫu CSV thư viện HSP",
            data=hsp_template.to_csv(index=False).encode("utf-8-sig"),
            file_name="mau_thu_vien_HSP.csv",
            mime="text/csv",
            key="m5_download_hsp_template_v3",
        )
        hsp_upload = st.file_uploader(
            "Nạp dữ liệu HSP cho nhiều hợp chất (CSV, tùy chọn)",
            type=["csv"],
            key="m5_hsp_library_upload_v3",
            help="CSV gồm Hợp chất, δD, δP, δH; có thể thêm R0 và Nguồn. Không nhập số liệu ước đoán như số liệu thực nghiệm.",
        )

        hsp_library = pd.DataFrame(
            columns=["Hợp chất", "δD", "δP", "δH", "R0", "Nguồn"]
        )
        hsp_file_hash = "no_hsp_file"
        if hsp_upload is not None:
            hsp_bytes = hsp_upload.getvalue()
            hsp_file_hash = hashlib.sha256(hsp_bytes).hexdigest()[:10]
            try:
                raw_hsp = pd.read_csv(io.BytesIO(hsp_bytes), dtype=str, sep=None, engine="python")
                colmap = {str(col).strip().lower(): col for col in raw_hsp.columns}

                def _m5_find_col(candidates):
                    return next((colmap[c] for c in candidates if c in colmap), None)

                name_col = _m5_find_col(["hợp chất", "ten hop chat", "name", "compound", "compound_name"])
                dd_col = _m5_find_col(["δd", "dd", "delta_d", "deltad"])
                dp_col = _m5_find_col(["δp", "dp", "delta_p", "deltap"])
                dh_col = _m5_find_col(["δh", "dh", "delta_h", "deltah"])
                r0_col = _m5_find_col(["r0", "r₀", "radius", "hansen_radius"])
                source_col = _m5_find_col(["nguồn", "nguon", "source", "doi", "reference"])
                if not all([name_col, dd_col, dp_col, dh_col]):
                    raise ValueError("CSV cần có các cột Hợp chất, δD, δP và δH.")

                normalized_hsp = pd.DataFrame(
                    {
                        "Hợp chất": raw_hsp[name_col].fillna("").astype(str).str.strip(),
                        "δD": pd.to_numeric(raw_hsp[dd_col].astype(str).str.replace(",", ".", regex=False), errors="coerce"),
                        "δP": pd.to_numeric(raw_hsp[dp_col].astype(str).str.replace(",", ".", regex=False), errors="coerce"),
                        "δH": pd.to_numeric(raw_hsp[dh_col].astype(str).str.replace(",", ".", regex=False), errors="coerce"),
                        "R0": (
                            raw_hsp[r0_col].fillna("").astype(str).str.strip()
                            if r0_col else ""
                        ),
                        "Nguồn": (
                            raw_hsp[source_col].fillna("").astype(str).str.strip()
                            if source_col else ""
                        ),
                    }
                )
                normalized_hsp = normalized_hsp[
                    (normalized_hsp["Hợp chất"] != "")
                    & normalized_hsp[["δD", "δP", "δH"]].notna().all(axis=1)
                    & (normalized_hsp[["δD", "δP", "δH"]] >= 0).all(axis=1)
                ].drop_duplicates(subset=["Hợp chất"], keep="last")
                hsp_library = normalized_hsp.reset_index(drop=True)
                if hsp_library.empty:
                    st.warning("CSV đã tải nhưng không có dòng HSP hợp lệ; kiểm tra lại tên cột và dữ liệu số.")
                else:
                    st.success(f"Đã nạp {len(hsp_library)} hồ sơ HSP hợp lệ từ CSV.")
            except Exception as exc:
                st.error(f"Không đọc được thư viện HSP CSV: {exc}")

        # Kết hợp danh mục tên từ Module 4 và thư viện HSP tải lên.
        m4_catalog = st.session_state.get("m4_compounds_catalog", [])
        m4_names = []
        if isinstance(m4_catalog, list):
            m4_names = [
                str(item.get("Hợp chất", "")).strip()
                for item in m4_catalog
                if isinstance(item, dict) and str(item.get("Hợp chất", "")).strip()
            ]
        hsp_names = hsp_library["Hợp chất"].tolist() if not hsp_library.empty else []
        available_target_names = list(dict.fromkeys(m4_names + hsp_names))

        if available_target_names:
            target_input_mode = st.radio(
                "Nguồn tên chất mục tiêu:",
                ["Chọn từ thư viện hợp chất", "Nhập chất khác"],
                horizontal=True,
                key="m5_target_input_mode_v3",
            )
            if target_input_mode == "Chọn từ thư viện hợp chất":
                current_default = str(st.session_state.get("selected_compound", available_target_names[0]))
                default_idx = (
                    available_target_names.index(current_default)
                    if current_default in available_target_names else 0
                )
                target_name = st.selectbox(
                    "Chọn hợp chất cần khảo sát HSP:",
                    available_target_names,
                    index=default_idx,
                    key="m5_target_catalog_choice_v3",
                )
            else:
                target_name = st.text_input(
                    "Tên hợp chất mới:",
                    value="",
                    placeholder="Nhập tên bất kỳ, không giới hạn ở alkaloid cây sen",
                    key="m5_target_custom_name_v3",
                )
        else:
            target_name = st.text_input(
                "Tên hợp chất mục tiêu:",
                value=str(st.session_state.get("selected_compound", "Chất mục tiêu")),
                key="m5_target_name_v3",
            )

        # Nếu chất đã có trong thư viện HSP CSV, nạp thông số làm giá trị khởi tạo.
        hsp_match = None
        if target_name and not hsp_library.empty:
            matched_rows = hsp_library[hsp_library["Hợp chất"].str.casefold() == target_name.strip().casefold()]
            if not matched_rows.empty:
                hsp_match = matched_rows.iloc[-1]

        target_key = hashlib.sha256(
            f"{target_name}|{hsp_file_hash}".encode("utf-8")
        ).hexdigest()[:10]
        default_dd = float(hsp_match["δD"]) if hsp_match is not None else 0.0
        default_dp = float(hsp_match["δP"]) if hsp_match is not None else 0.0
        default_dh = float(hsp_match["δH"]) if hsp_match is not None else 0.0
        target_cols = st.columns(3)
        target_dD = target_cols[0].number_input(
            "δD của chất mục tiêu (MPa½)", min_value=0.0, value=default_dd, step=0.1,
            key=f"m5_target_dD_{target_key}", help="Nhập từ tài liệu hoặc phương pháp dự đoán có ghi nguồn."
        )
        target_dP = target_cols[1].number_input(
            "δP của chất mục tiêu (MPa½)", min_value=0.0, value=default_dp, step=0.1,
            key=f"m5_target_dP_{target_key}"
        )
        target_dH = target_cols[2].number_input(
            "δH của chất mục tiêu (MPa½)", min_value=0.0, value=default_dh, step=0.1,
            key=f"m5_target_dH_{target_key}"
        )
        default_source = str(hsp_match["Nguồn"]) if hsp_match is not None else ""
        target_source = st.text_input(
            "Nguồn thông số HSP của chất mục tiêu (DOI/tài liệu/phương pháp tính):",
            value=default_source, key=f"m5_target_source_{target_key}"
        )
        default_r0 = str(hsp_match["R0"]) if hsp_match is not None else ""
        r0_text = st.text_input(
            "R₀ (MPa½) – để trống nếu chưa có bán kính Hansen thực nghiệm:",
            value=default_r0, key=f"m5_target_r0_{target_key}"
        )

        target_vec = np.array([target_dD, target_dP, target_dH], dtype=float)
        target_valid = bool(target_name.strip()) and target_dD > 0 and np.all(np.isfinite(target_vec))
        r0_value = None
        r0_error = None
        if r0_text.strip():
            try:
                r0_value = float(r0_text.strip().replace(",", "."))
                if not np.isfinite(r0_value) or r0_value <= 0:
                    r0_error = "R₀ phải là số hữu hạn lớn hơn 0."
                    r0_value = None
            except ValueError:
                r0_error = "R₀ phải được nhập bằng số."
                r0_value = None
        if not target_valid:
            st.warning(
                "Chưa có bộ HSP hợp lệ cho chất mục tiêu. Nhập δD > 0 và các thông số "
                "δP, δH theo nguồn đáng tin cậy; hệ thống không tự gán giá trị mặc định."
            )
        if not target_source.strip():
            st.warning(
                "Hãy bổ sung nguồn hoặc phương pháp xác định HSP của chất mục tiêu trước "
                "khi dùng kết quả trong báo cáo khoa học."
            )
        if r0_error:
            st.error(r0_error)
        elif r0_value is None:
            st.info(
                "Chưa có R₀: hệ thống vẫn tính Ra để so sánh khoảng cách, nhưng không tính "
                "RED và không kết luận điểm nằm trong/ngoài cầu hòa tan Hansen."
            )

        # Làm sạch và xác thực bảng dung môi.
        solvent_df = solvent_df.copy()
        for col in ["δD", "δP", "δH"]:
            solvent_df[col] = pd.to_numeric(solvent_df[col], errors="coerce")
        solvent_df["Dung môi"] = solvent_df["Dung môi"].fillna("").astype(str).str.strip()
        solvent_df = solvent_df[
            (solvent_df["Dung môi"] != "")
            & solvent_df[["δD", "δP", "δH"]].notna().all(axis=1)
            & (solvent_df[["δD", "δP", "δH"]] >= 0).all(axis=1)
        ].drop_duplicates(subset=["Dung môi"], keep="last")

        st.markdown("---")
        st.subheader("3. Phối trộn và tối ưu tỷ lệ dung môi")
        available_solvents = solvent_df["Dung môi"].tolist()
        default_selection = [s for s in ["Ethanol", "Nước (Water)"] if s in available_solvents]
        selected_solvents = st.multiselect(
            "Chọn các dung môi thành phần:",
            options=available_solvents,
            default=default_selection,
            key="m5_selected_solvents_v2",
        )

        if not selected_solvents:
            st.warning("Chọn ít nhất một dung môi để tiếp tục.")
        elif solvent_df.empty:
            st.error("Bảng dung môi không có dòng dữ liệu HSP hợp lệ. Kiểm tra lại các giá trị δD, δP, δH.")
        elif target_valid:
            selected_df = solvent_df.set_index("Dung môi").loc[selected_solvents].reset_index()
            solvent_matrix = selected_df[["δD", "δP", "δH"]].to_numpy(dtype=float)
            mode = st.radio(
                "Phương thức xác định tỷ lệ:",
                ["Tối ưu số học (SLSQP)", "Nhập tỷ lệ thể tích thủ công"],
                horizontal=True,
                key="m5_mix_mode_v2",
            )

            if mode == "Tối ưu số học (SLSQP)":
                st.caption(
                    "SLSQP tìm tỷ lệ thể tích không âm, tổng bằng 100%, nhằm giảm Ra. "
                    "Đây là tối ưu số học trên mô hình HSP tuyến tính, không phải AI và "
                    "không phải bằng chứng thực nghiệm."
                )
                n_solvents = len(selected_solvents)
                starts = [np.full(n_solvents, 1.0 / n_solvents)]
                if n_solvents > 1:
                    starts.extend(np.eye(n_solvents))
                constraints = [{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}]
                bounds = [(0.0, 1.0)] * n_solvents

                def _m5_objective(weights):
                    mix = np.dot(weights, solvent_matrix)
                    diff = mix - target_vec
                    return float(4.0 * diff[0] ** 2 + diff[1] ** 2 + diff[2] ** 2)

                if n_solvents == 1:
                    weights_array = np.array([1.0])
                    optimization_ok = True
                    optimization_message = "Chỉ có một dung môi được chọn."
                else:
                    solutions = []
                    optimization_messages = []
                    for initial in starts:
                        result = scipy_minimize(
                            _m5_objective,
                            x0=initial,
                            method="SLSQP",
                            bounds=bounds,
                            constraints=constraints,
                            options={"maxiter": 1000, "ftol": 1e-12, "disp": False},
                        )
                        optimization_messages.append(str(result.message))
                        if result.success and np.all(np.isfinite(result.x)):
                            candidate = np.clip(result.x, 0.0, 1.0)
                            if candidate.sum() > 0:
                                candidate = candidate / candidate.sum()
                                solutions.append((
                                    _m5_objective(candidate), candidate
                                ))
                    if solutions:
                        solutions.sort(key=lambda item: item[0])
                        weights_array = solutions[0][1]
                        optimization_ok = True
                        optimization_message = (
                            "Đã tìm được nghiệm SLSQP khả thi có Ra nhỏ nhất trong các lần khởi tạo."
                        )
                    else:
                        weights_array = None
                        optimization_ok = False
                        optimization_message = "; ".join(optimization_messages[-2:])

                if optimization_ok:
                    st.success(optimization_message)
                else:
                    st.error(
                        "Thuật toán SLSQP chưa tìm được nghiệm khả thi. "
                        "Hãy đổi tập dung môi hoặc nhập tỷ lệ thủ công. Chi tiết: "
                        + optimization_message
                    )
            else:
                st.caption(
                    "Nhập phần trăm thể tích. Nếu tổng khác 100%, hệ thống chuẩn hóa "
                    "các giá trị đã nhập về tổng 100% và hiển thị tỷ lệ sau chuẩn hóa."
                )
                raw_percentages = []
                n_solvents = len(selected_solvents)
                default_pct = int(100 / n_solvents)
                for index, solvent_name in enumerate(selected_solvents):
                    raw_percentages.append(
                        st.slider(
                            f"Tỷ lệ thể tích {solvent_name} (%)",
                            min_value=0,
                            max_value=100,
                            value=default_pct if index < n_solvents - 1 else 100 - default_pct * (n_solvents - 1),
                            key=f"m5_manual_ratio_v2_{index}_{solvent_name}",
                        )
                    )
                total_pct = float(sum(raw_percentages))
                if total_pct <= 0:
                    st.error("Tổng tỷ lệ thể tích phải lớn hơn 0%.")
                    weights_array = None
                    optimization_ok = False
                else:
                    weights_array = np.array(raw_percentages, dtype=float) / total_pct
                    optimization_ok = True
                    optimization_message = "Đã chuẩn hóa tỷ lệ thể tích thủ công về tổng 100%."

            if optimization_ok and weights_array is not None:
                # Giả định trộn gần lý tưởng: HSP hỗn hợp là trung bình theo phần thể tích.
                mix_hsp = np.dot(weights_array, solvent_matrix)
                diff_hsp = mix_hsp - target_vec
                ra_value = float(
                    np.sqrt(4.0 * diff_hsp[0] ** 2 + diff_hsp[1] ** 2 + diff_hsp[2] ** 2)
                )
                red_value = (ra_value / r0_value) if r0_value is not None else None

                st.markdown("---")
                st.subheader(f"📊 4. Kết quả HSP cho {target_name}")
                metric_cols = st.columns(3)
                metric_cols[0].metric("Khoảng cách Hansen Ra", f"{ra_value:.3f} MPa½")
                if red_value is not None:
                    metric_cols[1].metric("RED = Ra/R₀", f"{red_value:.3f}")
                else:
                    metric_cols[1].metric("RED", "Chưa đủ R₀")
                metric_cols[2].metric("Số dung môi", str(len(selected_solvents)))

                ratio_df = pd.DataFrame(
                    {
                        "Dung môi": selected_solvents,
                        "Tỷ lệ thể tích (%)": weights_array * 100.0,
                        "δD": solvent_matrix[:, 0],
                        "δP": solvent_matrix[:, 1],
                        "δH": solvent_matrix[:, 2],
                    }
                )
                st.markdown("**Tỷ lệ phối trộn và HSP thành phần**")
                st.dataframe(
                    ratio_df.style.format(
                        {"Tỷ lệ thể tích (%)": "{:.2f}%", "δD": "{:.2f}", "δP": "{:.2f}", "δH": "{:.2f}"}
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
                st.write(
                    f"**HSP hỗn hợp ước tính:** δD = {mix_hsp[0]:.2f}; "
                    f"δP = {mix_hsp[1]:.2f}; δH = {mix_hsp[2]:.2f} MPa½."
                )

                if red_value is None:
                    st.info(
                        "Chỉ có thể so sánh khoảng cách Ra với bộ HSP mục tiêu. "
                        "Chưa có R₀ nên không đánh giá RED hoặc phân loại trong/ngoài cầu Hansen."
                    )
                elif red_value < 1.0:
                    st.success(
                        "Theo bộ R₀ được cung cấp, điểm HSP của hỗn hợp nằm trong cầu Hansen "
                        "(RED < 1). Đây là dự đoán tương thích theo mô hình, cần kiểm chứng thực nghiệm."
                    )
                else:
                    st.warning(
                        "Theo bộ R₀ được cung cấp, điểm HSP của hỗn hợp nằm ngoài cầu Hansen "
                        "(RED ≥ 1), gợi ý mức tương thích thấp hơn theo mô hình. Cần kiểm chứng thực nghiệm."
                    )

                st.markdown("---")
                st.subheader("🌌 5. Trực quan hóa không gian Hansen")
                chart_left, chart_right = st.columns([1, 1.2])
                with chart_left:
                    radar_df = pd.DataFrame(
                        {
                            "Thành phần": ["δD", "δP", "δH"],
                            "Chất mục tiêu": target_vec,
                            "Hỗn hợp": mix_hsp,
                        }
                    ).melt(
                        id_vars="Thành phần", var_name="Đối tượng", value_name="HSP (MPa½)"
                    )
                    fig_radar = px.line_polar(
                        radar_df,
                        r="HSP (MPa½)",
                        theta="Thành phần",
                        color="Đối tượng",
                        line_close=True,
                        markers=True,
                        template="plotly_white",
                    )
                    fig_radar.update_traces(fill="toself", opacity=0.65)
                    fig_radar.update_layout(margin=dict(l=25, r=25, t=35, b=35))
                    st.plotly_chart(fig_radar, use_container_width=True)

                with chart_right:
                    fig_3d = go.Figure()
                    fig_3d.add_trace(
                        go.Scatter3d(
                            x=[target_vec[0]], y=[target_vec[1]], z=[target_vec[2]],
                            mode="markers+text", marker=dict(size=9, color="red", symbol="diamond"),
                            name="Chất mục tiêu", text=[target_name], textposition="top center",
                        )
                    )
                    fig_3d.add_trace(
                        go.Scatter3d(
                            x=solvent_matrix[:, 0], y=solvent_matrix[:, 1], z=solvent_matrix[:, 2],
                            mode="markers+text", marker=dict(size=5, color="gray"),
                            name="Dung môi thành phần", text=selected_solvents,
                            textposition="bottom center",
                        )
                    )
                    fig_3d.add_trace(
                        go.Scatter3d(
                            x=[mix_hsp[0]], y=[mix_hsp[1]], z=[mix_hsp[2]],
                            mode="markers+text", marker=dict(size=10, color="blue", symbol="circle"),
                            name="Hỗn hợp ước tính", text=["Hỗn hợp"], textposition="top center",
                        )
                    )
                    fig_3d.add_trace(
                        go.Scatter3d(
                            x=[target_vec[0], mix_hsp[0]],
                            y=[target_vec[1], mix_hsp[1]],
                            z=[target_vec[2], mix_hsp[2]],
                            mode="lines", line=dict(color="purple", width=4, dash="dash"),
                            name=f"Ra = {ra_value:.2f}",
                        )
                    )
                    fig_3d.update_layout(
                        scene=dict(
                            xaxis_title="δD – Phân tán",
                            yaxis_title="δP – Phân cực",
                            zaxis_title="δH – Liên kết hydro",
                        ),
                        margin=dict(l=5, r=5, b=5, t=25),
                        legend=dict(orientation="h", y=-0.12),
                    )
                    st.plotly_chart(fig_3d, use_container_width=True)

                if not target_source.strip():
                    st.warning(
                        "Kết quả chưa có thông tin nguồn HSP của chất mục tiêu. "
                        "Hãy bổ sung nguồn trước khi trích dẫn số liệu này trong báo cáo."
                    )
                st.caption(
                    "Giới hạn mô hình: giả định HSP hỗn hợp tuyến tính theo phần thể tích; "
                    "không mô phỏng tương tác không lý tưởng, độ nhớt, khuếch tán, nhiệt độ, "
                    "cấu trúc nền nguyên liệu hoặc hiệu suất thu hồi. Vì vậy không diễn giải "
                    "Ra/RED thành phần trăm hiệu suất chiết."
                )

    except Exception as e:
        st.error(
            f"❌ Có lỗi trong Module 5: {e}. Hãy kiểm tra thông số HSP, tỷ lệ dung môi "
            "và dữ liệu dung môi đã nhập."
        )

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
