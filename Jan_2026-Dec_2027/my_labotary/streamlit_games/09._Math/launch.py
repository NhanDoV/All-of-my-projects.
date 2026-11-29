import streamlit as st
import pandas as pd    
from pathlib import Path

# ==========================================================
# PAGE CONFIGURATION
# ==========================================================
st.set_page_config(
    page_title="🏆Math Odyssey🚀",
    page_icon="∑",
    layout="wide"
)
st.title("🏆Math Odyssey🚀")

desc1, desc2, desc3, desc4 = st.columns(4, gap='large')
with desc1:
    st.write(":yellow[A journey through mathematics]")
with desc2:
    st.write(":green[Challenge your mathematical thinking.]")
with desc3:
    st.write(":blue[Expand your problem-solving skills.]")
with desc4:
    st.write(":red[Master the art of mathematical reasoning.]")

# ==========================================================
# CUSTOM UI CONFIGURATION
# ==========================================================
st.markdown("""
        <style>
        /* 1. FIX FONT SIZE: st.write() */
        [data-testid="stMarkdownContainer"] p,
        [data-testid="stMarkdownContainer"] li {
            font-size: 13px !important;
            line-height: 1.4 !important;
        }

        /* 2. FIX FONT SIZE: st.latex() */
        .katex {
            font-size: 14px !important;
        }

        /* Display equations */
        .katex-display > .katex {
            font-size: 15px !important;
        }

        /* 3. FIX SIDEBAR WIDTH */
        section[data-testid="stSidebar"] {
            width: 200px !important;
            min-width: 200px !important;
        }

        section[data-testid="stSidebar"] > div {
            width: 200px !important;
        }
        </style>
    """, unsafe_allow_html=True)

with st.sidebar:
    indicated_topic = ['Lượng giác', 'Hình học', 'XSTK', 'Ma trận', 
                       'Poly, Exp & Loga Eq', 'Graph theory', 'DSA',
                       'Game theory', 'Set theory & Modulo', 'Giải tích phức',
                       'ODE & PDE', 'Vi Tích phân', 'Dãy & chuỗi số',
                       'Giới hạn', 'Brainteaster', 'zMixed multipletopics',
                       'Option Pricing'
                    ]
    topic = st.radio('**:blue[Topic]**', sorted(indicated_topic))
    level = st.radio('**:red[Độ khó]**', ['Dễ', 'Trung bình', 'Khó', 'Cực khó'])

# Lưu ý rằng mỗi câu sẽ có format định dạng chia cột / hình bố trí khác nhau nên ta không ưu tiên tạo dict tổng hợp
if topic == "zMixed multipletopics":
    if level == "Dễ":
        with st.expander("**:green[Câu 1]**"):
            # Bố trí trục dọc
            st.write('Từ bốn số $6,7,8,9$; hãy tìm cặp số có $2$ chữ số khác nhau sao cho tích đó là lớn nhất')
            st.write('**:green[SOLUTION]**')

        with st.expander("**:green[Câu 2]**"):
            # Bố trí ngang
            c1, c2 = st.columns([1.2, 3], gap='medium')
            with c1:
                st.write('''
                        An old book has all pages numbered, starting from 1. One page was completely torn off, so the sum off all page number becomes 757. 

                        How many pages are there in this book?
                        ''')
            with c2:
                st.write('**:green[SOLUTION]**')

        with st.expander('**:green[Câu 3]**'):
            c1, c2 = st.columns([1.2, 3], gap='medium')
            with c1:
                st.write("""
                            A pedestrian starts walking from town A to town B. At the same time, another pedestrian starts walking from town B to town A. 
                            
                            They pass each other at noon and continue on their paths. One of them arrives at 4 PM, the other at 9 PM. 
                            
                            How many hours had each walked before passing each other?
                        """,
                        unsafe_allow_html=True)

        with st.expander('**:green[Câu 4]**'):
            c1, c2 = st.columns([1.1, 3], gap='medium')
            with c1:
                st.write("""
                            Two boats are crossing the river from opposite sides. 
                            - When they first meet, they are 720 feet from the near shore.
                            - When they reach the opposite shores, they stop for 10 minutes and cross the river again, but this time they meet 400 ft from the far shore. 

                            How wide is the river?""",
                        unsafe_allow_html=True)

        with st.expander('**:green[Câu 5]**'):
            c1, c2 = st.columns([1.2, 3], gap='medium')
            with c1:
                st.write("What is the `minimal natural number` that ends with digit 4 such that moving its last digit to the first position (i.e. 1234 => 4123) increases it exactly `fourfold`?")

    elif level == 'Trung bình':
        with st.expander("**:green[Câu 1]**"):
            c1, c2 = st.columns([1.1, 3], gap='medium')
            with c1:
                st.write("""
                            - A hollow cone of semi-vertical angle arctan( 1 / 2) is fixed vertex-downwards with its axis vertical and is being filled with water at a constant rate k. 
                            - A spider which can run at speed u is asleep at the end of a web, hanging at a height h0 vertically above the vertex. 
                            
                            Find, in terms of k and h0, the minimum value of u that will enable the spider to escape a soaking, assuming that he starts to run upwards as soon as the water touches his feet.
                        """, 
                        unsafe_allow_html=True)

        with st.expander("**:green[Câu 2]**"):
            c1, c2 = st.columns([1, 3], gap='medium')
            with c1:
                st.write('Bẻ một que diêm thành 3 đoạn, tính xác suất để 3 đoạn này lập thành một tam giác')

        with st.expander("**:green[Câu 3]**"):
            c1, c2 = st.columns([1, 3], gap='medium')
            with c1:
                st.write('Tìm $z$ biết rằng')
                st.write('$\\qquad \\quad z \\, = \\, \\dfrac{1}{1 + \\dfrac{1}{ 1 + \\dfrac{1}{1 + \\dfrac{1}{\\; \\vdots \\;}} } }$')

        with st.expander("**:green[Câu 4]**"):
            c1, c2 = st.columns([1, 3], gap='medium')
            with c1:
                st.write('What are the last 4 digits of 2015^(2013^2014)?')

        with st.expander("**:green[Câu 5]**"):
            c1, c2 = st.columns([1, 3], gap='medium')
            with c1:
                st.write('What is the 100 th digit to the right of the decimal point in the decimal representation of') 
                st.write('( 1 + sqrt 2 )^3000')

        with st.expander("**:green[Câu 6]**"):
            c1, c2 = st.columns([1, 3], gap='medium')
            with c1:
                st.write("How many digits would the 2023^(4^5) have in decimal system?")

    # tương tự cho các level khác
    elif level == 'Khó':
        with st.expander("**:green[Câu 1]**"):
            st.write("We cut the zero-one interval into 4 parts by selecting 3 seperator points, uniformly and independently from the zero-one interval. What is the probability that the 4 segments can formed a quadrilateral", 
                     unsafe_allow_html=True)

elif topic == 'Option Pricing':
    if level == 'Dễ':
        with st.expander("**:green[Câu 1]**"):
            c1, c2 = st.columns([1, 2], gap='large')
            with c1:
                st.write(" Given two assets that have expected excess returns of 7 and 4, and given their `expected covariance matrix`:")
                st.latex("\\left[ \\begin{array}{cc} 2 & 1 \\\\ 1 & 1 \\end{array} \\right] ")
                st.write("What is the maximum `expected Sharpe ratio` that you can achieve by combining the two assets into a `portfolio`?")

elif topic == 'DSA':
    if level == 'Dễ':
        with st.expander("**:green[Câu 1]**"):
            c1, c2 = st.columns([1, 2], gap='large')
            with c1:
                st.markdown(""" 
                            We have a sequence of numbers 

                                 2    0    2    4    2    0    2    5            
                        """)
                st.write("Each turn we can swap the positions of any two numbers. What is the minimum number of turns needed to sort this sequence to make it increase")
                options = ["A. 6", "B. 5", "C. 4", "D. 3", "E. 2", "F. 7"]
                columns = st.columns(3)
                for idx, res in enumerate(options):
                    col = columns[idx % 3]
                    with col:
                        st.write(res)

        with st.expander("**:green[Câu 2]**"):
            c1, c2 = st.columns([1.75, 2], gap='medium')
            with c1:
                st.write("""
                            A company has 1000 sample products of identical appearance but different quality. 
                            
                            A scale F is a toolbox that can compare sample X to Y and return a boolean TRUE if X is better than Y and FALSE if otherwise.
                            
                            What is the minimum number of comparisons needed (apply scale between two samples), to ensure we `find the best and the worst` among those 1000 products
                        """, unsafe_allow_html=True)
                options = ["A. 2000", "B. 1998", "C. 1498", "D. 1001", "E. 2*log2(1000)"]
                columns = st.columns(5)
                for idx, res in enumerate(options):
                    col = columns[idx % 5]
                    with col:
                        st.write(res)

if topic == "Lượng giác":
    if level == "Dễ":
        with st.expander("**:green[Câu 1]**"):
            c1, c2 = st.columns([1, 2.5], gap='large')
            with c1:
                st.write("Tính $\\sin \\dfrac{\\pi}{12}$")
                trig_key = f"see_answer_{level}_{topic}_1"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    st.write('Dễ thấy rằng $\\dfrac{\\pi}{12} = \\dfrac{\\pi}{3} - \\dfrac{\\pi}{4}$ và')
                    st.success('$\\; \\boxed{\\sin (\\alpha \\pm \\beta) \\, = \\, \\sin \\alpha \\cdot \\cos \\beta \\; \\pm \\; \\cos \\alpha \\cdot \\sin \\beta}$')

                    with c2:
                        cleft, cright = st.columns([2, 3], gap='medium')
                        with cleft:
                            st.write('Ngoài ra, ta đã biết')
                            st.latex('''
                                    \\begin{array}{rcl}
                                    \\sin \\dfrac{\\pi}{3} = \\dfrac{\\sqrt{3}}{2} 
                                    & , & \\cos \\dfrac{\\pi}{3} = \\dfrac{1}{2} 
                                    \\\\ 
                                    \\\\
                                    \\sin \\dfrac{\\pi}{4} = \\dfrac{\\sqrt{2}}{2} 
                                    & , & \\cos \\dfrac{\\pi}{4} = \\dfrac{\\sqrt{2}}{2}
                                    \\end{array}
                                    ''')
                        with cright:
                            st.write('Do đó,')
                            st.write('''$\\qquad \\begin{array}{rcl} \\sin \\dfrac{\\pi}{12} \\; = \\; \\sin \\left( \\dfrac{\\pi}{3} - \\dfrac{\\pi}{4} \\right) &=& \\sin \\dfrac{\\pi}{3} \\cdot \\cos \\dfrac{\\pi}{4} \\; - \\; \\cos \\dfrac{\\pi}{3} \\cdot \\sin \\dfrac{\\pi}{4} \\\\ \\\\ &=& \\quad \\dfrac{3}{2} \\cdot \\dfrac{\\sqrt{2}}{2} \\; - \\; \\dfrac{1}{2} \\cdot \\dfrac{\\sqrt{2}}{2} \\\\ \\\\ &=& \\color{Green} \\boxed{ \\dfrac{ \\sqrt{6} - \\sqrt{2} }{4} } \\end{array}$''')

        with st.expander("**:green[Câu 2]**"):
            c1, c2 = st.columns([0.9, 3], gap='medium')
            with c1:
                st.write("Rút gọn biểu thức lượng giác sau:")
                st.latex("\\cos \\dfrac{\\pi}{7} \\; - \\; \\cos \\dfrac{2\\pi}{7} \\; + \\; \\cos \\dfrac{3\\pi}{7}")
                trig_key = f"see_answer_{level}_{topic}_2"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))

                st.write("Đặt $\\color{Blue} \\boxed{A = \\cos \\dfrac{\\pi}{7} \\; - \\; \\cos \\dfrac{2\\pi}{7} \\; + \\; \\cos \\dfrac{3\\pi}{7}}$")
                med = st.selectbox("Để xử lý tổng này, ta có thể nhân nó với một đại lượng khác, chẳng hạn", 
                                    ["2sin (π/7)", "2sin (2π/7)", "2sin (3π/7)"])
                
                if see_answer:
                    with c2:
                        cleft, cright = st.columns([5, 6])
                        with cleft:
                            if med == "2sin (π/7)":
                                st.success("$\\begin{cases} \\cos \\alpha \\cdot \\sin \\beta = \\dfrac{1}{2} \\left( \\sin (\\alpha + \\beta) - \\sin (\\alpha - \\beta) \\right) \\\\ \\sin \\alpha \\; = \\; \\sin (\\pi - \\alpha) \\end{cases}$")
                                st.write("Ta có,")                                
                                st.latex("""
                                    \\begin{array}{rcl} 
                                        A_1 &:=& 2 \\cos \\dfrac{\\pi}{7} \\cdot \\sin \\dfrac{\\pi}{7} \\; = \\; \\sin \\dfrac{2 \\pi}{7}
                                        \\tiny{ \\qquad } \\\\ \\\\
                                        A_2 &:=& 2 \\cos \\dfrac{2 \\pi}{7} \\cdot \\sin \\dfrac{\\pi}{7} \\; = \\; \\sin \\dfrac{3\\pi}{7} - \\sin \\dfrac{\\pi}{7}
                                        \\tiny{ \\qquad } \\\\ \\\\
                                        A_3 &:=& 2 \\cos \\dfrac{3 \\pi}{7} \\cdot \\cos \\dfrac{\\pi}{7} \\; = \\; \\sin \\dfrac{4\\pi}{7} - \\sin \\dfrac{2\\pi}{7}
                                    \\end{array}
                                     """)
                            else:
                                st.success("$\\begin{cases} \\cos \\alpha \\cdot \\sin \\beta = \\dfrac{1}{2} \\left( \\sin (\\alpha + \\beta) - \\sin (\\alpha - \\beta) \\right) \\\\ \\sin \\alpha \\; = \\; \\sin (\\pi - \\alpha) \\qquad \\sin \\left(- \\alpha \\right) \\; = \\; - \\sin \\alpha \\end{cases}$")
                                st.write("Ta có,")
                                if med == "2sin (2π/7)":
                                    st.latex("""
                                        \\begin{array}{rcl} 
                                            A_1 &:=& 2 \\cos \\dfrac{\\pi}{7} \\cdot \\sin \\dfrac{2\\pi}{7} \\; = \\; \\sin \\dfrac{3 \\pi}{7} - \\sin \\left( \\dfrac{-\\pi}{7} \\right)
                                            \\tiny{ \\qquad } \\\\ \\\\
                                            A_2 &:=& 2 \\cos \\dfrac{2 \\pi}{7} \\cdot \\sin \\dfrac{2\\pi}{7} \\; = \\; \\sin \\dfrac{4\\pi}{7}
                                            \\tiny{ \\qquad } \\\\ \\\\
                                            A_3 &:=& 2 \\cos \\dfrac{3 \\pi}{7} \\cdot \\sin \\dfrac{2\\pi}{7} \\; = \\; \\sin \\dfrac{5\\pi}{7} - \\sin \\dfrac{\\pi}{7}
                                        \\end{array}
                                        """)
                                else:
                                    st.latex("""
                                        \\begin{array}{rcl} 
                                            A_1 &:=& 2 \\cos \\dfrac{\\pi}{7} \\cdot \\sin \\dfrac{3\\pi}{7} \\; = \\; \\sin \\dfrac{4 \\pi}{7} - \\sin \\left( \\dfrac{-2\\pi}{7} \\right)
                                            \\tiny{ \\qquad } \\\\ \\\\
                                            A_2 &:=& 2 \\cos \\dfrac{2 \\pi}{7} \\cdot \\sin \\dfrac{3\\pi}{7} \\; = \\; \\sin \\dfrac{5\\pi}{7} - \\sin \\left( \\dfrac{-\\pi}{7} \\right)
                                            \\tiny{ \\qquad } \\\\ \\\\
                                            A_3 &:=& 2 \\cos \\dfrac{3 \\pi}{7} \\cdot \\sin \\dfrac{3\\pi}{7} \\; = \\; \\sin \\dfrac{6\\pi}{7}
                                        \\end{array}
                                        """)
                        with cright:
                            st.write("- Rút gọn $A_1 - A_2 + A_3$, ta được")
                            if med == "2sin (π/7)":
                                st.latex("""
                                    \\begin{array}{rcl}
                                    2 A \\cdot \\sin \\dfrac{\\pi}{7} & = & \\sin \\dfrac{\\pi}{7} + \\left[ \\sin \\dfrac{4 \\pi}{7} - \\sin \\dfrac{3 \\pi}{7} \\right]
                                    \\\\ \\\\
                                            & = & \\quad \\sin \\dfrac{\\pi}{7}
                                    \\end{array}
                                    """)
                                st.write("- Mà $\\sin \\dfrac{\\pi}{7} \\neq 0,$ chia 2 về cho $\\sin \\dfrac{\\pi}{7}$,")
                            elif med == "2sin (2π/7)":
                                st.latex("""
                                    \\begin{array}{rcl}
                                    2 A \\cdot \\sin \\dfrac{2\\pi}{7} & = & \\sin \\dfrac{5\\pi}{7} + \\left[ \\sin \\dfrac{3 \\pi}{7} - \\sin \\dfrac{4 \\pi}{7} \\right] - \\left[ \\sin \\dfrac{\\pi}{7} + \\sin \\dfrac{-\\pi}{7} \\right]
                                    \\\\ \\\\
                                            & = & \\quad \\sin \\dfrac{2\\pi}{7}
                                    \\end{array}
                                    """)
                                st.write("- Mà $\\sin \\dfrac{2\\pi}{7} \\neq 0,$ chia 2 về cho $\\sin \\dfrac{2\\pi}{7}$,")
                            else:
                                st.latex("""
                                    \\begin{array}{rcl}
                                    2 A \\cdot \\sin \\dfrac{3\\pi}{7} & = & \\sin \\dfrac{4\\pi}{7} + \\left[ \\sin \\dfrac{2 \\pi}{7} - \\sin \\dfrac{5 \\pi}{7} \\right] - \\left[ \\sin \\dfrac{6\\pi}{7} + \\sin \\dfrac{-\\pi}{7} \\right]
                                    \\\\ \\\\
                                            & = & \\quad \\sin \\dfrac{3\\pi}{7}
                                    \\end{array}
                                    """)
                                st.write("- Mà $\\sin \\dfrac{3\\pi}{7} \\neq 0,$ chia 2 về cho $\\sin \\dfrac{3\\pi}{7}$,")

                            st.success("$\\qquad \\qquad \\qquad \\qquad \\boxed{ A \\; = \\; \\dfrac{1}{2} }$")

        with st.expander("**:green[Câu 3]**"):
            c1, c2 = st.columns([1, 3], gap='medium')
            with c1:
                st.write("Tính: $\\sin^{-1} \\left( \\cos \\dfrac{43 \\pi}{30} \\right)$")
                trig_key = f"see_answer_{level}_{topic}_3"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))

                if see_answer:
                    st.write('Lưu ý rằng')
                    st.success("$\\boxed{ \\begin{array}{ccl} \\cos (\\pi + \\alpha) &=& - \\cos \\alpha \\\\ \\cos \\beta &=& \\sin \\left( \\dfrac{\\pi}{2} - \\beta \\right) \\end{array} }$")
                    with c2:
                        cleft, cright = st.columns([2, 3], gap='medium')
                        with cleft:
                            st.write('Ta có')
                            st.write('$\\qquad \\begin{array}{rcl} \\cos \\dfrac{43 \\pi}{30} &=& \\cos \\left( \\pi + \\dfrac{13 \\pi}{30} \\right)  \\\\ \\\\ &=& - \\cos \\dfrac{13 \\pi}{30} \\end{array}$')
                            st.write('và,')
                            st.write('$\\qquad \\begin{array}{rcl} \\cos \\dfrac{13 \\pi}{30} &=& \\sin \\left( \\dfrac{\\pi}{2} - \\dfrac{13 \\pi}{30} \\right)  \\\\ \\\\ &=& \\quad \\sin \\dfrac{\\pi}{15} \\end{array}$')
                        with cright:
                            st.write('Suy ra')
                            st.latex('''
                                \\begin{array}{rcl} 
                                    \\sin^{-1} \\left( \\cos \\dfrac{43 \\pi}{30} \\right) &=& \\sin^{-1} \\left( - \\cos \\dfrac{13 \\pi}{30} \\right) 
                                    \\\\ \\\\
                                    & = & - \\sin^{-1} \\left( \\cos \\dfrac{13 \\pi}{30} \\right) \\\\ \\\\
                                    & = & - \\sin^{-1} \\left( \\sin \\dfrac{\\pi}{15} \\right) \\\\ \\\\
                                    & = & \\color{Green} \\boxed{- \\dfrac{\\pi}{15}}
                                \\end{array}
                            ''')

        with st.expander("**:green[Câu 4]**"):
            c1, c2 = st.columns([1, 2.5], gap='large')
            with c1:
                st.write("Giải PT")
                st.write('$\\qquad \\sin x \\, + \\, \\sin 2x \\, + \\, \\sin 3x \\; = \\; 0$')

    elif level == "Trung bình":
        with st.expander("**:green[Câu 1]**"):
            # Bố trí ngang
            st.write('Trong các phát biểu sau, phát biểu nào là đúng?')
            options = ["$A. \\; \\tan(\\pi) > \\sin(\\pi)$", 
                       "$B. \\; \\sin\\left( 1 / 10000 \\right) > \\cos\\left( 1 / 10000 \\right)$", 
                       "$C. \\; 3^{3^{100000}} > 4^{2^{100000}}$", 
                       "$D. \\; \\log_{2^{1000}}\\left( 3^{100} \\right) < \\log_{3^{10000}}\\left( 2^{1000} \\right)$", 
                       "$E.$ Tất cả đều SAI"]
            columns = st.columns([0.9, 1.5, 0.8, 1.5, 0.9], gap='medium')
            for idx, option in enumerate(options):
                col = columns[idx]
                with col:
                    st.write(option)
            
            trig_key = f"see_answer_{level}_{topic}_1"
            see_answer = st.button("Xem lời giải", key=hash(trig_key))

            if see_answer:
                cleft, cright = st.columns([3, 2], gap='medium')
                with cleft:
                    st.write("""
                - Dễ dàng thấy rằng :red[$A$] và :red[$B$] là các đáp án :red[SAI], bởi $\\begin{cases} \\tan \\pi = 0 \\\\ \\sin \\pi = 0 \\end{cases} \\text{ and } \\begin{cases} \\sin(1/10000) & \\to & 0 \\\\ \\cos(1 / 10000) & \\to & 1 \\end{cases}$
                
                - **:green[$C$ ĐÚNG]**. Thật vậy, ta thực hiện **:blue[logarithm]** liên tiếp 2 lần cả hai vế để so sánh, ta có

                $\\qquad \\begin{array}{ccl} \\ln \\left( \\ln  3^{\\left( 3^{100000} \\right)} \\right) &=& 100000 \\cdot (\\ln 3) + \\ln(\\ln 3) \\\\ & > & 100000 \\cdot (\\ln 2) + \\ln(\\ln 4) \\, = \\, \\ln \\left( \\ln  4^{\\left( 2^{100000} \\right)} \\right) \\end{array}$

                Vậy, :green[$3^{3^{100000}} > 4^{2^{100000}}$]
                    """)
                with cright:
                    st.write("""
                - :red[$D$ SAI]. Lưu ý rằng :orange[$\\log_a b = \\ln b / \\ln a$], do đó

                $ \\left. \\begin{array}{c} \\ln_{\\left( 2^{1000} \\right)}(3^{100}) &=& \\dfrac{100 \\cdot \\ln 3}{1000 \\cdot \\ln 2} &=& \\dfrac{1}{10} \\cdot \\left( \\log_2 3 \\right) \\\\ \\\\ \\ln_{\\left( 3^{10000} \\right)}(2^{1000}) &=& \\dfrac{1000 \\cdot \\ln 2}{10000 \\cdot \\ln 3} &=& \\dfrac{1}{10} \\cdot \\left( \\log_3 2 \\right) \\end{array} \\right \\rbrace $

                Mà $\\left( \\log_3 2 \\right) \\; < \\; 1 \\; < \\; \\left( \\log_2 3 \\right)$

                $ \\Rightarrow \\quad \\ln_{\\left( 2^{1000} \\right)}(3^{100}) > \\ln_{\\left( 3^{10000} \\right)}(2^{1000}) $
                """)

        with st.expander("**:green[Câu 2]**"):
            c1, c2 = st.columns([1, 3], gap='medium')
            with c1:
                st.write("Giải phương trình lượng giác sau:")
                st.latex("\\quad \\dfrac{\\cos x \\left( 1 - 2 \\sin x \\right)}{\\left( 1 - \\sin x \\right) \\left( 1 + 2 \\sin x \\right)} \\, = \\, \\sqrt{3}")
                trig_key = f"see_answer_{level}_{topic}_2"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))

                if see_answer:
                    st.latex("\\text{TXĐ: } \\color{Red} \\sin x \\not \\in \\left \\lbrace -\\dfrac{1}{2}, 1 \\right \\rbrace \\qquad \\qquad")
                    st.write("$\\Leftrightarrow x \\not \\in \\left \\lbrace -\\dfrac{\\pi}{6} + 2k\\pi, \\dfrac{\\pi}{2} + 2k\\pi \\right \\rbrace, k \\in \\mathbb{Z}$")
                    with c2:
                        cleft, cright = st.columns([3, 2], gap='medium')
                        with cleft:
                            st.write("- PT đã cho tương đương với:")
                            st.latex("""
                                \\begin{array}{lcl}
                                \\quad \\left( 1 - 2 \\sin x \\right) \\cos x &=& \\sqrt{3} \\left( 1 + 2 \\sin x \\right) \\left( 1 - \\sin x \\right) \\\\
                                    \\qquad \\color{Blue} \\tiny{(\\text{vì}  \\sin 2x = 2 \\sin x \\cos x )} \\\\
                                \\Rightarrow \\quad \\cos x - \\sin 2x &=& \\sqrt{3} \\left( 1 - 2 \\sin^2 x + 2 \\sin x - \\sin x \\right) \\\\
                                   & & \\color{Blue} \\qquad \\tiny{(\\text{vì}  \\cos 2x = 1 - 2 \\sin^2 x )} \\\\
                                \\Rightarrow \\quad \\cos x - \\sqrt{3} \\sin x &=&  \\sin 2x + \\sqrt{3} \\cos 2x \\\\
                                \\\\
                                \\Rightarrow \\quad 2 \\cos \\left( x + \\dfrac{\\pi}{3} \\right) &=& 2 \\cos \\left( 2x - \\dfrac{\\pi}{6} \\right) \\\\
                                \\end{array}
                            """)
                            st.write("- Vậy, $\\left( x + \\dfrac{\\pi}{3} \\right) = \\pm \\left( 2x - \\dfrac{\\pi}{6} \\right) + 2k\\pi, k \\in \\mathbb{Z}$")

                    with cright:
                        st.write("- TH1: $x + \\dfrac{\\pi}{3} = 2x - \\dfrac{\\pi}{6} + 2k\\pi$")
                        st.latex("\\Rightarrow x = \\dfrac{\\pi}{2} + 2k\\pi, k \\in \\mathbb{Z} \\quad (\\color{Red} \\text{loại})")
                        st.write("- TH2: $x + \\dfrac{\\pi}{3} = -2x + \\dfrac{\\pi}{6} + 2k\\pi$")
                        st.latex("\\Rightarrow \\color{Green} \\boxed{x = -\\dfrac{\\pi}{6} + \\dfrac{2k\\pi}{3}, k \\in \\mathbb{Z}}")

        with st.expander("**:green[Câu 3]**"):
            c1, c2 = st.columns([1, 3])
            with c1:
                st.write('Tìm $x \\in [0, 2 \\pi]$ biết rằng')
                st.write("$\\qquad \\quad \\arccos ( \\cos x ) = \\dfrac{x}{2}$")
                _, click, _ = st.columns([2, 4, 1])
                with click:
                    trig_key = f"see_answer_{level}_{topic}_3"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))

                if see_answer:
                    with c2:
                        cleft, cmid, cright = st.columns([6,5,6], gap='medium')
                        with cleft:
                            st.write('Nhắc lại định lý hàm ngược của $\\cos$ với $\\arccos$,')
                            st.success('$\\arccos ( \\cos \\alpha ) = \\begin{cases} \\alpha \\qquad \\text{ if } \\alpha \\in [0, \\pi) \\\\ \\\\ 2\\pi - \\alpha \\quad \\alpha \\in [\\pi, 2\\pi] \\end{cases}$')
                        with cmid:
                            st.write('- TH 1: $x \\in [0, \\pi],$ ta có')
                            st.write('$\\qquad x \\, = \\, \\dfrac{x}{2} \\; \\Rightarrow \\; x \\, = \\, 0$')
                            st.write('- TH 2: $x \\in [\\pi, 2\\pi],$ ta có')
                            st.write('$\\qquad 2\\pi - x \\, = \\, \\dfrac{x}{2} \\; \\Rightarrow \\; x \\, = \\, \\dfrac{4\\pi}{3}$')
                        with cright:
                            st.write('Cả 2 nghiệm đều thỏa điều kiện xác định, do đó')
                            st.success('$\\qquad \\boxed{x \\in \\left \\lbrace 0, \\dfrac{4\\pi}{3} \\right \\rbrace}$')

    elif level == "Khó":
        with st.expander("**:green[Câu 1]**"):
            c1, c2 = st.columns([1, 3], gap='medium')
            with c1:
                st.write("Tính: $\\sin \\dfrac{\\pi}{10}$")
                trig_key = f"see_answer_{level}_{topic}_1"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))

                if see_answer:
                    st.write("Các công thức mà ta sẽ cần ở bài này gồm:")
                    st.success("$\\boxed{ \\begin{array}{rcl} \\sin x &=& \\cos \\left( \\dfrac{\\pi}{2} - x \\right) \\\\ \\\\ \\sin 2 \\alpha &=& 2 \\sin \\alpha \\cdot \\cos \\alpha \\\\ \\\\ \\cos 3 \\beta &=& 4 \\cos^3 \\beta - 3 \\cos \\beta \\end{array} }$")
                    with c2:
                        cleft, cright = st.columns([2, 3], gap='small')
                        with cleft:
                            st.write("- Đầu tiên, ta có")
                            st.write("$\\qquad \\qquad \\qquad \\sin \\dfrac{2\\pi}{10} \\, = \\, \\cos \\dfrac{3\\pi}{10}$")
                            st.write('- Áp dụng lần lượt các công thức :red[nhân đôi] và :blue[nhân ba] cho vế trái và vế phải,')
                            st.write("$\\qquad \\quad \\begin{array}{rcl} \\color{Red}{2 \\sin \\dfrac{\\pi}{10} \\cos \\dfrac{\\pi}{10}} & = & \\color{Cyan}{4 \\cos^3 \\dfrac{\\pi}{10} - 3 \\cos \\dfrac{\\pi}{10}} \\end{array}$")
                            st.write("dẫn đến")
                            st.latex("\\cos \\dfrac{\\pi}{10} \\cdot \\left[ 4 \\cos^2 \\dfrac{\\pi}{10} - 2 \\sin \\dfrac{\\pi}{10} - 3 \\right] = 0")
                        with cright:
                            st.write("- Dễ thấy $\\cos \\dfrac{\\pi}{10} \\neq 0$ nên $\\boxed{4 \\cos^2 \\dfrac{\\pi}{10} - 2 \\sin \\dfrac{\\pi}{10} - 3 = 0}$ ")
                            st.write("- Đặt $t = \\sin \\dfrac{\\pi}{10}$ với điều kiện $t \\in (0, 1)$ vì $\\dfrac{\\pi}{10} \\in \\left(0, \\dfrac{\\pi}{2} \\right),$ phương trình trên trở thành")
                            st.latex('4 (1 - t^2) - 2 t - 3 = 0 \\; \\Rightarrow \\; \\boxed{4t^2 + 2t - 1 = 0}')
                            st.write("- Lúc này, ta được $t = \\dfrac{-1 \\pm \\sqrt{5} }{4}$, và kết hợp với điều kiện $t \\in (0, 1)$, ta được")
                            st.latex("\\color{Green} \\boxed{\\sin \\dfrac{\\pi}{10} \\, := t \\, = \\dfrac{-1 + \\sqrt{5}}{4}}")

        with st.expander("**:green[Câu 2]**"):
            c1, c2 = st.columns([1, 2.5], gap='medium')
            with c1:
                st.write("Tính: $\\sin \\dfrac{\\pi}{15}$")
                trig_key_2 = f"see_answer_{level}_{topic}_2"
                see_answer_2 = st.button("Xem lời giải", key=hash(trig_key_2))

                if see_answer_2:
                    st.write('- Dễ thấy rằng $\\dfrac{\\pi}{15} \\; = \\; \\dfrac{\\pi}{6} \\, - \\, \\dfrac{\\pi}{10}$, ngoài ra')
                    st.success('$\\sin \\left( \\alpha - \\beta \\right) = \\sin \\alpha \\cdot \\cos \\beta \\; - \\; \\cos \\alpha \\cdot \\sin \\beta$')
                    with c2:
                        cleft, cright = st.columns([5, 9])
                        with cleft:
                            st.write('- Ở câu 1 trên, ta đã tính được')
                            st.write('$\\qquad \\boxed{ \\sin \\dfrac{\\pi}{10} \\, = \\, \\dfrac{-1 + \\sqrt{5}}{4}}$')
                            st.write('do đó')
                            st.write('$\\qquad \\begin{array}{rcl} \\cos \\dfrac{\\pi}{10} &=& \\sqrt{1 - \\sin^2 \\dfrac{\\pi}{10}} \\\\ \\\\ &=& \\sqrt{1 - \\left( \\dfrac{\\sqrt{5} - 1}{4} \\right)^2} \\\\ \\\\ &=& \\sqrt{ \\dfrac{5 + \\sqrt{5}}{8} } \\end{array}$')
                        with cright:
                            st.write('- Các giá trị lượng giác của $\\dfrac{\\pi}{6}$ đều đã được biết đến với $\\color{Red} \\cos \\dfrac{\\pi}{6} = \\dfrac{\\sqrt{3}}{2}$ và $\\color{Red} \\sin \\dfrac{\\pi}{6} = \\dfrac{1}{2}$, do đó')
                            st.latex('''
                                \\begin{array}{rcl}
                                \\sin \\dfrac{\\pi}{15} &=& \\sin \\dfrac{\\pi}{6} \\cdot \\cos \\dfrac{\\pi}{10} - \\cos \\dfrac{\\pi}{6} \\cdot \\sin \\dfrac{\\pi}{10} 
                                \\\\ \\\\
                                    & = & \\dfrac{1}{2} \\cdot \\dfrac{ \\sqrt{5 + \\sqrt{5}} }{2 \\sqrt{2} } \\; - \\; \\dfrac{\\sqrt{3}}{2} \\cdot \\left( \\dfrac{\\sqrt{5} - 1}{4} \\right)
                                \\\\ \\\\
                                    & = & \\dfrac{1}{4} \\left[ \\sqrt{ \\dfrac{5 + \\sqrt{5}}{2} } \\; - \\; \\dfrac{\\sqrt{3} \\left( \\sqrt{5} - 1 \\right) }{2} \\right]
                                \\\\ \\\\
                                    & = & \\color{Green} \\boxed{ \\dfrac{1}{4} \\sqrt{ 7 - 5 \\sqrt{5} - \\sqrt{6 (5 - \\sqrt{5} ) } } }
                                \\end{array}
                                ''')

        with st.expander("**:green[Câu 3]**"):
            c1, c2 = st.columns([1, 3], gap='medium')
            with c1:
                st.write('Cho $\\alpha, \\beta \\in \\left( 0, \\tfrac{\\pi}{2} \\right)$, giả sử rằng')
                st.write('$\\qquad \\quad \\sin \\alpha = \\dfrac{3}{5}$ và $\\cos \\beta = \\dfrac{12}{13}$')
                st.write('Hãy xác định giá trị của $\\sin \\left( \\dfrac{\\alpha + \\beta}{2} \\right)$')

    elif level == "Cực khó":
       with st.expander("**:green[Câu 1]**"):
            c1, c2 = st.columns([1, 3], gap='medium')
            with c1:
                st.write("CMR:")
                st.write("$\\qquad \\displaystyle \\sin \\left( \\sum_{i=1}^n w_i \\alpha_i \\right) \\; \\geq \\; \\sum_{i=1}^n w_i \\sin \\alpha_i$")
                st.write('trong đó $\\alpha_i \\in (0, \\pi) \\; \\forall i$ và $w_i \\in (0, 1)$ thỏa')
                st.write('$\\qquad \\qquad \\qquad \\displaystyle \\sum_{i=1}^n \\alpha_i \\, = \\, 1$')
                st.write('Từ đó, xác định GTLN của')
                st.write('$\\qquad \\qquad \\sin A + \\sin B + \\sin C$')
                st.write('với $A, B, C$ là $3$ góc của một tam giác bất kỳ.')
                _, click, _ = st.columns([2, 4, 1])
                with click:
                    trig_key = f"see_answer_{level}_{topic}_1"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                cleft, cright = st.columns(2)
                if see_answer:
                    with cleft:
                        st.write("**:green[Solution]**")
                        st.write('- Đặt $f(x) = \\sin x$ và ta sẽ chứng minh $f$ là **:blue[concave]** trên miền $\\color{Blue} (0, \\pi)$')
                        st.write('$\\qquad$ Thật vậy')
                        st.write('$\\qquad \\qquad \\dfrac{\\partial^2 f}{\\partial x^2} \\, = \\, - \\sin x \\; < \\; 0 \\quad \\forall x \\in (0, \\pi)$')
                        st.write('- Áp dụng BĐT Jensen cho :blue[hàm concave] trên $(0, \\pi)$, ta được')
                        st.write("$\\qquad \\qquad  \\qquad \\boxed{\\displaystyle \\sin \\left( \\sum_{i=1}^n w_i \\alpha_i \\right) \\; \\geq \\; \\sum_{i=1}^n w_i \\sin \\alpha_i}$")
                        st.write('trong đó $\\alpha_i \\in (0, \\pi) , \\quad w_i \\in (0, 1) \\qquad \\forall i = \\overline{1, \\ldots, n}\\quad$ và')
                        st.write('$\\qquad \\qquad \\qquad \\qquad \\qquad \\displaystyle \\sum_{i=1}^n \\w_i \\, = \\, 1$')
                    with cright:
                        st.write('- Thay $n = 3$ và $w_1 = w_2 = w_3 = \\tfrac{1}{3}$ và $(\\alpha_i)_{1,2,3}$ lần lượt là các góc $A, B, C$. Khi đó, áp dụng BĐT Jensen và tổng 3 góc trong một tam giác, ta được')
                        st.latex('''
                                    \\begin{array}{rcl}
                                        \\dfrac{1}{3} \\left( \\sin A + \\sin B + \\sin C \\right) & \\leq & \\sin \\left( \\dfrac{A + B + C}{3} \\right)
                                        \\\\ \\\\
                                        & = & \\quad \\sin \\dfrac{\\pi}{3} \\quad = \\quad \\dfrac{\\sqrt{3}}{2}
                                    \\end{array}
                                ''')
                        st.write('do đó, ')
                        st.write('$\\qquad \\qquad \\qquad \\color{Green} \\boxed{\\sin A + \\sin B + \\sin C \\; \\leq \\; \\dfrac{3 \\sqrt{3}}{2}}$')

       with st.expander("**:green[Câu 2]**"):
            c1, c2 = st.columns([1, 3], gap='medium')
            with c1:
                st.write('Tính $\\sin \\dfrac{\\pi}{8}$ và $\\sin \\dfrac{\\pi}{16}$')
                st.write('Từ đó, suy ra $\\sin \\dfrac{\\pi}{2^n}$')

       with st.expander("**:green[Câu 3]**"):
            c1, c2 = st.columns([1, 3], gap='medium')
            with c1:
                st.write('Xác định GTNN của')
                st.latex('\\tan^2 A + \\tan^2 B + \\tan^2 C')
                st.write('với $ABC$ là tam giác có $3$ góc nhọn')

       with st.expander("**:green[Câu 4]**"):
            c1, c2 = st.columns([1, 3], gap='medium')
            with c1:
                st.write('Tính $\\cos \\dfrac{\\pi}{8}$ và $\\cos \\dfrac{\\pi}{16}$')
                st.write('Từ đó, suy ra $\\cos \\dfrac{\\pi}{2^n}$')

elif topic == 'Graph theory':
    if level == 'Dễ':
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns([2, 3.2], gap='medium')
            with c1:
                st.write('A city is composed of 3 parallel east-west streets and 4 parallel north-south streets:')
                st.markdown("""
                    <style>
                    .custom-grid {
                        display: grid;
                        grid-template-columns: repeat(3, 1fr); /* 3 cột */
                        grid-template-rows: repeat(2, auto);   /* 2 hàng */
                        gap: 0; /* Không khoảng cách giữa ô */
                        border: 1.2px solid #000; /* Viền ngoài */
                    }
                    .grid-cell {
                        border: 1px solid #000; /* Viền ô */
                        padding: 15px;
                        text-align: center;
                        font-size: 12px;
                        background-color: white;
                    }
                    </style>
                """, unsafe_allow_html=True)

                # HTML grid
                grid_html = """
                <div class="custom-grid">
                    <div class="grid-cell"> </div>
                    <div class="grid-cell"> </div>
                    <div class="grid-cell"> </div>
                    <div class="grid-cell"> </div>
                    <div class="grid-cell"> </div>
                    <div class="grid-cell"> </div>
                </div>
                """

                # Hiển thị grid
                _, c, _ = st.columns([1,9,1])
                with c:
                    st.markdown(grid_html, unsafe_allow_html=True)

                st.write(''' 
                            - There are 12 intersections and 17 street segments. 
                            - A policeman needs to visit every street segment, but he wants to take the shortest path. 
                            The policeman can start at any intersection, and he can only traverse streets, going from one intersection to another.

                            How many street segments are there in the shortest path that visits each street segment at least once? 
                        ''')
            with c2:
                cleft, cright = st.columns([3, 5])
                with cleft:
                    trig_key = f"see_answer_{level}_{topic}_3"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))

                if see_answer:
                    with cright:
                        img_path = Path(__file__).parent / "assets" / "graph_theory" / f"pic_01.png"
                        if img_path.exists():
                            st.image(img_path)

elif topic == 'Poly, Exp & Loga Eq':
    if level == 'Dễ':
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns([1, 2])
            with c1:
                st.write('Giải PT')
                st.write('$\\qquad \\qquad \\log_{\\left( \\log_5 x \\right)} 5 \\; = \\; 2$')

        with st.expander('**:green[Câu 2]**'):
            c1, c2 = st.columns([1, 2])
            with c1:
                st.write('Giải PT')
                st.write('$\\qquad (\\sqrt{10} + 1)^{\\log_3 x} - (\\sqrt{10} - 1)^{\\log_3 x} = 5x$')

        with st.expander('**:green[Câu 3]**'):
            st.write('Rút gọn')
            st.write('$\\qquad \\sqrt{1 + 2\\sqrt{1 + 3\\sqrt{1 + 4\\sqrt{1 + \\ldots}}}}$')

    elif level == 'Trung bình':
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns([1, 2])
            with c1:
                st.write('Cho $a, b \\in \\mathbb{R}$ thỏa $\\dfrac{a}{b} + \\dfrac{b}{a} = 2,$ hãy tính')
                st.write('$\\qquad \\qquad \\left( \\dfrac{a}{b} \\right)^{2027} + \\left( \\dfrac{b}{a} \\right)^{2027}$')

        with st.expander('**:green[Câu 2]**'):
            c1, c2 = st.columns([1, 2])
            with c1:
                st.write('Cho $\\alpha, \\beta, \\gamma$ là các nghiệm của phương trình')
                st.write('$\\qquad \\qquad x^3 - 3x + 9 = 0$')
                st.write('Hãy xác định chính xác giá trị của biểu thức')
                st.write('$\\qquad \\quad \\dfrac{\\alpha^2}{\\beta \\cdot \\gamma} + \\dfrac{\\beta^2}{\\alpha \\cdot \\gamma} + \\dfrac{\\gamma^2}{\\beta \\cdot \\alpha}$')

        with st.expander('**:green[Câu 3]**'):
            st.write('Giải PT')
            st.write('$\\qquad x \\; = \\; \\sqrt{x + \\sqrt{x + \\sqrt{x + \\ldots }}}$')

    elif level == 'Khó':    
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns([1, 3], gap='medium')
            with c1:
                st.write('Giải PT')
                st.write('$\\qquad 3 \\, = \\, \\sqrt[3]{x + \\sqrt[3]{x + \\sqrt[3]{x + \\ldots} } }$')

        with st.expander('**:green[Câu 2]**'):
            c1, c2 = st.columns([1, 3], gap='medium')
            with c1:
                st.write("Find a polynomial of degree 3 with leading coefficient 1 and roots equal to the squares of roots of the polynomial", unsafe_allow_html=True) 
                st.latex(r"z^3 - 5z + 2") 

elif topic == "Giới hạn":
    if level == 'Dễ':
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns(2)
            with c1:
                st.write('Tính $\\displaystyle \\lim_{n \\to \\infty} \\left( \\sqrt{n^2 + n + 1} - n \\right)$')
                trig_key = f"see_answer_{level}_{topic}_1"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))

        with st.expander('**:green[Câu 2]**'):
            st.write('Cho số nguyên $k > 2$, hỏi chuỗi nào trong các chuỗi sau đây sẽ triệt tiêu về $0$ khi $x \\to \\infty$')
            col_ans = st.columns(4)
            options = ["$a_k = ((2k + 1) / (2k + 2))^x$", 
                       "$b_k = (2k - 1)^x$", 
                       "$c_k = (2k + 1)^x$", 
                       "$d_k = ((2k - 1) / (2k - 2))^x$"]
            for idx, option in enumerate(col_ans):
                col = col_ans[idx]
                with col:
                    st.write(options[idx])

            trig_key = f"see_answer_{level}_{topic}_2"
            see_answer = st.button("Xem lời giải", key=hash(trig_key))

        with st.expander('**:green[Câu 3]**'):
            c1, c2 = st.columns(2)
            with c1:
                st.write('Tính $\\displaystyle \\lim_{n \\to \\infty} \\left( \\sum_{k=1}^n \\dfrac{k}{n} \\right)$')

    elif level == "Trung bình":
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns(2)
            with c1:
                st.write('Tính $\\displaystyle \\lim_{n \\to \\infty} \\left( \\dfrac{n-3}{n+3} \\right)^n$')
                trig_key = f"see_answer_{level}_{topic}_1"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))

        with st.expander('**:green[Câu 2]**'):
            c1, c2 = st.columns(2)
            with c1:
                st.write('Tính $\\displaystyle \\lim_{x \\to 0} \\dfrac{\\exp({x^2}) - \\cos x}{x^2}$')
                trig_key = f"see_answer_{level}_{topic}_2"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))

        with st.expander('**:green[Câu 3]**'):
            c1, c2 = st.columns(2)
            with c1:
                st.write('Tính $\\displaystyle \\lim_{x \\to \\infty} \\dfrac{\\log (\\sin x)}{\\log x}$')
                trig_key = f"see_answer_{level}_{topic}_3"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))

        with st.expander('**:green[Câu 4]**'):
            c1, c2 = st.columns(2)
            with c1:
                st.write('Tính $\\displaystyle \\lim_{x \\to 0} \\dfrac{\\sin x - \\tan x}{x^3}$')
                trig_key = f"see_answer_{level}_{topic}_4"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))

        with st.expander('**:green[Câu 5]**'):
            c1, c2 = st.columns(2)
            with c1:
                st.write('Tính $\\displaystyle \\lim_{n \\to \\infty} \\left( \\sum_{k=1}^n \\dfrac{1}{k(k+1)} \\right)$')

    elif level == 'Khó':
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns(2)
            with c1:
                st.write('Tính $\\displaystyle \\lim_{n \\to \\infty} \\left( \\sum_{k=1}^n \\dfrac{k^2}{n^3} \\right)$')

        with st.expander('**:green[Câu 2]**'):
            c1, c2 = st.columns(2)
            with c1:
                st.write('Tính $\\displaystyle \\lim_{n \\to \\infty} \\left( \\sum_{k=1}^n \\dfrac{k^3}{n^4} \\right)$')

    elif level == 'Cực khó':
        with st.expander('**:green[Câu 1]**'):
            st.write("Below is a list of asymptotic complexities of eight functions, each with input of length N:")
            options = [ "A. O(N^3)", "B. O(Log(N))", "C. O(Sqrt(N))", "D. O(N * log(N))", 
                        "E. O(2^N)", "F. O(N^N)", "G. O(N!)", "H. O(Log(Log(N)))"] 
            columns = st.columns(4)
            for i, col in enumerate(columns):
                with col:
                    st.write(options[2 * i])
                    st.write(options[2 * i + 1])
            st.write("Sort the functions by order of growth, with slower-growing functions first. Your solution should be a sequence of letters corresponding to the functions above. For example, `BACFDEHG`. ")

elif topic == "XSTK":
    if level == "Dễ":
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns([1, 3])
            with c1:
                st.write('The three distinct entries of a `2 x 2 symmetric matrix` are drawn from the `uniform distribution` [-60, 60]. What is the `expected determinant` of the matrix?')
                trig_key = f"see_answer_{level}_{topic}_1"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
            
        with st.expander('**:green[Câu 2]**'):
            c1, c2 = st.columns([1, 3])
            with c1:
                st.write('Two points are chosen, uniformly and independently distributed, on a line of length 60. What is average (expected) distance between them?')
                trig_key = f"see_answer_{level}_{topic}_2"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))

        with st.expander('**:green[Câu 3]**'):
            c1, c2 = st.columns([1, 2], gap='medium')
            with c1:
                st.write("""
                            You need to forecast a number that will be drawn from a continuous uniform distribution between 0 and 60. 
                            - You will be charged 3 dollars for every unit you overestimate (so if the number is 10 and you say 12, then you will be charged 2 * 3 = 6 dollars), and you will be charged 1 dollar for every unit you underestimate. 
                            - If you forecast correctly, then you will not be charged at all. 
                            
                            What number should you forecast to minimize your expected cost?
                        """)

        with st.expander('**:green[Câu 4]**'):
            c1, c2 = st.columns([1, 2.5])
            with c1:
                st.write("""
                            Assume that one can flip a fair coin once every second and will do so for 100 years without stopping. 
                            
                            **:blue[True]** or **:red[false]**: one will not observe a sequence of 100 consecutive heads with 99.99% probability.
                        """)
                
        with st.expander('**:green[Câu 5]**'):
            c1, c2 = st.columns([2.25, 3])
            with c1:
                st.write(r"When flipped, a biased coin has a probability of 0.9 for heads. If you get \$1 for heads and lose \$10 for tails, what is your expected wealth after $10$ tosses?")
                options = ["A. One cannot know from the given information.", "B. Expected wealth < 0", 
                           "C. Expected wealth = 0", "D. Expected wealth > 0"]
                columns = st.columns([3, 2])
                for idx, text in enumerate(options):
                    with columns[idx % 2]:
                        st.write(text)

        with st.expander('**:green[Câu 6]**'):
            c1, c2 = st.columns([2, 3])
            with c1:
                st.write("""
                            There are :green[4 green] and :red[60 red] apples in a basket. 
                            They are removed one-by-one, `without replacement`, until all :green[4 green ones] are extracted.

                            What is the **expected number of apples** that will be left in the basket?
                        """, unsafe_allow_html=True)

        with st.expander('**:green[Câu 7]**'):
            c1, c2 = st.columns([2, 3])
            with c1:
                st.write("""
                            There are :green[4 green] and :red[60 red] apples in a basket. 
                            They are removed one-by-one, `without replacement`, until all :green[4 green ones] are extracted. 

                            What is the **expected number of :red[red apples]** that will be left in the basket?
                        """, unsafe_allow_html=True)

        with st.expander('**:green[Câu 8]**'):
            c1, c2 = st.columns([2, 3])
            with c1:
                st.write(r"""
                            The height of men (in inches) in the US is approximately normally distributed with mean 68 inches and standard deviation of 5 inches. 
                            - (a) A door frame manufacturer wants to build door frames such that only 2\% of all men have to duck their head when walking through the door. 
                            How high does the door frame need to be? 
                            - (b) The weight of men in the US has mean 168 pounds with standard deviation 25 pounds. 
                            The correlation between weight and height is 0.35. What conclusions can you make if the correlation were -0.5? 
                            What is your best guess of a man’s height if you are told that he weighs 160 pounds?
                        """, unsafe_allow_html=True)

        with st.expander('**:green[Câu 9]**'):
            c1, c2 = st.columns([1, 2])
            with c1:
                st.write("""
                            We have 3 random variables A, B, C with `corr(A, B) = 0.9`  and `corr(B, C) = 0.8`. 
                            
                            Is it possible if corr(A, C) = 0.1
                        """, unsafe_allow_html=True)

        with st.expander('**:green[Câu 10]**'):
            c1, c2 = st.columns([1, 2])
            with c1:
                st.write("""
                            - You have 2 coins, one of which is faulty: it has a head on both sides. 
                            - You randomly draw a coin, and, without examining it, toss it 5 times. As it happens, you get 5 heads in a row. 
                            
                            What’s the **probability** that it’s the **faulty** one?
                        """, unsafe_allow_html=True)

        with st.expander('**:green[Câu 11]**'):
            c1, c2 = st.columns([1, 2])
            with c1:
                st.write(r'''
                        - When flipped a biased coin has a probability of 0.99 for Heads. 
                        - You will receive \$1 for $H$ and lose \$100 for $T$. 
                        
                        What is your expected wealth after 4500 tosses?
                        ''')

        with st.expander('**:green[Câu 12]**'):
            c1, c2 = st.columns([1, 2])
            with c1:
                st.write("""
                            **In a cave** 
                            
                            You are trapped in a dark cave with three indistinguishable exits on the walls. 
                            - One of the exits takes you :blue[3 hours] to travel and takes you outside. 
                            - One of the other exits takes :orange[1 hour] to travel and the other takes :red[2 hours], but both drop you **back in the original cave** through the ceiling, which is unreachable from the floor of the cave. 
                            - You have no way of marking which exits you have attempted. 
                        
                            What is the expected time it takes for you to get outside?
                        """, unsafe_allow_html=True)

    elif level == 'Trung bình':
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns([2, 3.5], gap='medium')
            with c1:
                st.write("In a sequence of fair coin tosses, what is the probability P of getting `HHH` before `THH`?")
                options = ["A. 0 < P < 0.08", "B. 0.08 < P < 0.11", "C. 0.11 < P < 0.14", "D. 0.14 < P < 0.2", "E. 0.2 < P < 1"]
                columns = st.columns(3)
                for idx, text in enumerate(options):
                    with columns[idx % 3]:
                        st.write(text)

        with st.expander('**:green[Câu 2]**'):
            c1, c2 = st.columns([1.5, 2])
            with c1:
                st.write("What is the expected number of (fair) coin flips to get")
                cl, cr = st.columns(2)
                with cl: st.write("a) HHH")
                with cr: st.write("b) THH")

        with st.expander('**:green[Câu 3]**'):
            c1, c2 = st.columns([1, 2])
            with c1:
                st.write("""
                            Given a fair coin, and 2 players A and B. 
                            - A will win the game if he hit HHT. 
                            - B will win the game if he hit HTT. 

                            Find P(A wins this game)
                        """)

        with st.expander('**:green[Câu 4]**'):
            c1, c2 = st.columns([1, 2])
            with c1:
                st.write("Nine boys and seven girls are seated randomly around a circular table with 16 seats. Find the **expected number** of girl-boy neighbors. <br><br> For example, in the seating beside there are four such pairs.",
                              unsafe_allow_html=True)
                st.latex("""
                        \\begin{array}{c} 
                            \\textbf{G} & \\textbf{B} & \\text{B} & \\text{B} & \\text{B} & \\text{B} \\\\
                            \\text{G} & & & & & \\text{B} \\\\ 
                            \\text{G} & & & & & \\textbf{B} \\\\ 
                            \\text{G} & \\text{G} & \\textbf{G} & \\textbf{B} & \\text{B} & \\textbf{G} \\ 
                        \\end{array}                
                    """)

        with st.expander('**:green[Câu 5]**'):
            c1, c2 = st.columns([1.5, 2])
            with c1:
                st.write("""
                            There is a round table with 16 seats. 8 men and 8 women are going to sit at this table. 

                            What is the **probability** of the 16 seats being occupied so that none of the women sit next to another woman?
                        """, unsafe_allow_html=True)

        with st.expander('**:green[Câu 6]**'):
            c1, c2 = st.columns([1.5, 2])
            with c1:
                st.write("""
                            Four women and four men are assigned seats at random at a round table. 
                            
                            What is the **probability** that **:red[no two persons of the same sex]** will be **sitting next to each other**?
                        """, unsafe_allow_html=True)
                
        with st.expander('**:green[Câu 7]**'):
            c1, c2 = st.columns([1.5, 2])
            with c1:
                st.write("""
                            **The Inverse Transform Method for MC Simulation** 
                            
                            - Let $U$ be a uniform random variable on the interval $(0, 1)$. 
                            - For any continuous distribution function F define the random variable $X = F^{-1}(U)$
                            
                            What is the distribution of $X$?
                        """, unsafe_allow_html=True)

        with st.expander('**:green[Câu 8]**'):
            c1, c2 = st.columns([1, 2.5], gap='medium')
            with c1:
                st.write("""
                            Consider a game where we are allowed to throw a dice 3 times, and we win an amount equal to the number on the dice. 
                            
                            We are allowed to stop when we want and obtain the value corresponding to the last throw, but if we throw it 3 times, we must accept the last value. How much is this **game worth**?
                        """, unsafe_allow_html=True)
                
        with st.expander('**:green[Câu 9]**'):
            c1, c2 = st.columns([1, 2.5], gap='medium')
            with c1:
                st.write("""
                            **Seating arrangement**
                            - A person is planning to seat 17 people around a circular table with a random generator. 
                            - However, they want to sit next to someone specific, so they rerun the generator until the first plan which puts them next to each other. 
                            
                            Assume that the generator functions in a way where each seating arrangement is equally likely. What is the expected value of the number of unsuccessful plans?
                        """, unsafe_allow_html=True)

        with st.expander('**:green[Câu 10]**'):
            c1, c2 = st.columns([1, 2.5], gap='medium')
            with c1:
                st.write("""
                            **Guest & Chairs** 

                            Ten guests take a seat at a table with ten chairs, without noticing the nameplates that specify which guest should sit on which chair. 
                            
                            Assuming that each seating arrangement is equally likely, find the variance of the number of guests who happen to be on a correct chair.
                        """, unsafe_allow_html=True)

    elif level == 'Khó':
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns([1, 2.5], gap='medium')
            with c1:
                st.write("""
                            Triangle $ABC$ has sides of length 45, 60, and 75. Place a point $D$ randomly and uniformly inside the triangle. 

                            What is the expected value of the sum of perpendicular distances from point D to the triangle's three sides?
                        """)
                trig_key = f"see_answer_{level}_{topic}_1"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))

        with st.expander('**:green[Câu 2]**'):
            c1, c2 = st.columns([1.1, 2.5], gap='medium')
            with c1:
                st.write("""
                            Three `riflemen` $A$, $B$, and $C$ take turns shooting at a target. 
                            - The first rifleman to hit the target gets 2002 dollars. 
                            - $A$ shoots first, $B$ second, and $C$ third, after which the cycle repeats again with $A$, 
                            until one of the riflemen hits the target. Each hits the target with probability 0.5. 

                            What is rifleman $A$'s `expected winnings` in dollars?                
                        """, unsafe_allow_html=True)

        with st.expander('**:green[Câu 3]**'):
            c1, c2 = st.columns([1, 2.25], gap='medium')
            with c1:
                st.write("""
                            There are ten islands in a line. Between each pair of consecutive islands, there are two bridges, one strong and one weak.                             
                            - There are no bridges between non-consecutive islands) 
                            - There is no way to tell if a bridge is strong or weak except to walk over it. 
                            - A strong bridge allows you to cross safely. A weak bridge immediately breaks and disappears when walked on, and you fall into the water and are carried back to the first island. 

                            You are situated on the first island and want to get to the tenth island. What is the **:red[expected number of strong bridges]** you will cross en route to the tenth island?
                        """, unsafe_allow_html=True)

        with st.expander('**:green[Câu 4]**'):
            c1, c2 = st.columns([1, 2.25], gap='medium')
            with c1:
                st.write("""
                            There are ten islands in a line. Between each pair of consecutive islands, there are two bridges, one strong and one weak. 
                            - There are no bridges between non-consecutive islands. 
                            - There is no way to tell if a bridge is strong or weak except to walk over it.
                            - A strong bridge allows you to cross safely. A weak bridge immediately breaks and disappears when walked on, and you fall into the water and are carried back to the first island. 
                            
                            You are situated on the first island and want to get to the tenth island. What is the **:red[expected number of bridges]** you will cross en route to the tenth island?
                        """,
                          unsafe_allow_html=True)

        with st.expander('**:green[Câu 5]**'):
            c1, c2 = st.columns([1, 2.25], gap='medium')
            with c1:
                st.write("""
                            Two archers shoot at a target. 
                            The distance of each shot from the center of the target is uniformly distributed from 0 to 1, independently of the other shot.

                            What is the PDF (probability density function) of the distance from the center for the winning shot?
                        """, unsafe_allow_html=True)

        with st.expander('**:green[Câu 6]**'):
            c1, c2 = st.columns([1, 2.25], gap='medium')
            with c1:
                st.write("""
                            A, B and C play chess together. 
                            - In each game they all have 1/2 chance of winning the game. 
                            - The winner of a game will continue to play with the other (for example, if A wins B, A will continue to play with C). 
                            - The champion is the one that wins 2 games in a row.
                            
                            If A and B play first, what is the probability of A, B, C becomes the champion?
                        """, unsafe_allow_html=True)

    elif level == 'Cực khó':
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns([1, 2.1], gap='medium')
            with c1:
                st.write("""
                            - An ant and a blind spider are on opposite corners of a cube. 
                            - The ant is stationary and the spider moves at random from one corner to another along the edges only. 
                            
                            What is the **:green[expected number of turns before the spider reaches the ant]**?
                        """, unsafe_allow_html=True)

        with st.expander('**:green[Câu 2]**'):
            c1, c2 = st.columns([1, 2], gap='medium')
            with c1:
                st.write("""
                            - A bug crawls along the edges of a regular tetrahedron ABCD with edges length 1. 
                            - It starts at A and at each vertex chooses its next edge at random (so it has a 1/3 chance of going back along the edge it came on, and a 1/3 chance of going along each of the other two). 
                            
                            Find the **probability** that after it has crawled a distance 7 it is again at A.
                        """, unsafe_allow_html=True)


elif topic == 'Hình học':
    if level == "Dễ":
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns([1, 3])
            with c1:
                st.write('Cho thửa đất hình thang $ABCD$ với đáy $AB = 12$ m và $CD = 20$ m. Trên các cạnh $AD$ và $BC$, lần lượt lấy các điểm $M, N$ sao cho $MN$ song song với các đáy, đồng thời nó cũng chia $ABCD$ thành 2 phần có diện tích bằng nhau. Tính độ dài đoạn $MN$.')
                trig_key = f"see_answer_{level}_{topic}_1"
                # see_answer = st.button("Xem lời giải", key=hash(trig_key))

        with st.expander('**:green[Câu 2]**'):
            c1, c2 = st.columns([1, 3], gap='medium')
            with c1:
                st.write('Let $\\Omega$ be a square-base prymarid. Its height is 20m and rge side of base is 24m. Consider the centroids of the 4 triangular faces and the center of the base, which create another prymarid $\\Lambda$ (up-side down) What is the volumn of B?')
                trig_key = f"see_answer_{level}_{topic}_2"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))

                if see_answer:
                    with c2:
                        cleft, cright = st.columns([5, 2])
                        with cleft:
                            st.write("**:green[SOLUTION]**")

                        with cright:
                            img_path = Path(__file__).parent / "assets" / "hhoc/easy" / f"hh_02.png"
                            if img_path.exists():
                                st.image(img_path)

        with st.expander('**:green[Câu 3]**'):
            c1, c2 = st.columns([1, 3])
            with c1:
                st.write("Cho tam giác $ABC$ vuông tại $A$, có $AB=6\\,\\text{cm}$, $AC=8\\,\\text{cm}$. Gọi $H$ là đường cao kẻ từ $A$ và $M$ là trung điểm của $BC$. Tính độ dài đoạn $HM$.")

    elif level == 'Trung bình':
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns([1, 2.5])
            with c1:
                st.write(''' 
                    - Let $F$ be a transformation of a `plane` where any point $A$ (except the origin) with **polar coordinate** 
                    $A(r, \\phi)$ is transformed into a point $B = F(A)$ with polar coordinates $B (1/r, \\phi)$. 
                    - Let $C$ be the `boundary of a circle` with `radius` 0.5 and its `center` being 0.5 away from the origin. 
                     
                    What is the shape of $F(C)$?
                ''')

        with st.expander('**:green[Câu 2]**'):
            c1, c2 = st.columns([1, 2], gap='medium')
            with c1:
                st.write("Given a cube A, take the centers of all its faces and connect them to form a polyhedron B. Then, take the centroids (centers) of the faces of B and connect them to form another polyhedron C. What is the **ratio of the volume** of `A` to the volume of `C`?")
                trig_key = f"see_answer_{level}_{topic}_2"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))

                if see_answer:
                    img_path = Path(__file__).parent / "assets" / "hhoc/medium" / f"hh_02.png"
                    if img_path.exists():
                        st.image(img_path)

                    with c2:
                        cleft, cright = st.columns([5, 2])
                        with cleft:
                            st.write("**:green[SOLUTION]**")

    elif level == 'Khó':
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns([2, 5], gap='medium')
            with c1:
                st.write('''
                        There is a unit cube with `internal mirror faces`. A ray is emitted into the cube from one vertex, reflects off four faces (without touching vertices or edges), and stops at the opposite vertex from which it started. 
                        What is the minimum possible distance the ray travels? 
                        
                        [The answer should be decimal format approximated to 4 digits of precision, i.e. format a.bcd as in 1.234. ]
                        ''')
                trig_key = f"see_answer_{level}_{topic}_1"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))

                if see_answer:
                    img_path = Path(__file__).parent / "assets" / "hhoc/hard" / f"hh_01.png"
                    if img_path.exists():
                        st.image(img_path)

                    with c2:
                        cleft, cright = st.columns([5, 2])
                        with cleft:
                            st.write("**:green[SOLUTION]**")

        with st.expander('**:green[Câu 2]**'):
            c1, c2 = st.columns([2, 5], gap='medium')
            with c1:
                st.write("""
                        Trong $Oxy$ cho hình chữ nhật $ABCD$ với $I(6; 2)$ là giao điểm 2 đường chéo $AC$ và $BD$. 
                        Gọi $M(1;5) \\in AB$ và $E$ là trung điểm của $CD$ thuộc đường thẳng $(\\Delta): x+y-5=0$. 
                        Hãy viết phương trình đường thằng $AB$
                    """)

                trig_key = f"see_answer_{level}_{topic}_2"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))

                if see_answer:
                    img_path = Path(__file__).parent / "assets" / "hhoc/hard" / f"hh_02.png"
                    if img_path.exists():
                        st.image(img_path)

                    with c2:
                        cleft, cright = st.columns([5, 2])
                        with cleft:
                            st.write("**:green[SOLUTION]**")

    elif level == 'Cực khó':
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns([1, 2], gap='medium')
            with c1:
                st.write("Let S(X) be the area of a triangle X. Consider a point O inside a triangle ABC. <br> Let A'   be the point where line AO meets BC, and similarly for B' and C'. Suppose that", unsafe_allow_html=True) 
                st.latex("S( AOB' ) =  S(  BOC' )  =  S( COA')  =  1 \\quad \\small{\\text{ (unit square)}}")
                st.write("What is the length of the range of possible values of S(ABC), if the range is [a, b] then write the  value of b - a")

elif topic == 'Ma trận':
    if level == 'Dễ':
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns([1, 2])
            with c1:
                st.write('Let $A$ is a :red[skew-symmetric] matrix, i.e $A = -A^{T}$')
                st.write('Prove that $-A^2$ is :blue[symmetric] and :blue[non-negative define] matrix')

        with st.expander('**:green[Câu 2]**'):
            a, b = st.columns([2, 3])
            with a:
                st.write("You have a function F that computes the product of matrices. If X is MxN matrix and Y is NxK matrix then F(X,Y) is going to output matrix product X*Y and take MxNxK nanoseconds. <br> You need to calculate a product of five matrices, P = A * B * C * D * E. The dimensions of the matrices are as follows:", 
                        unsafe_allow_html=True)
                c1,c2,c3,c4,c5 = st.columns(5)
                with c1: st.write("A is 2x100,")
                with c2: st.write("B is 100x10,")
                with c3: st.write("C is 10x10,")            
                with c4: st.write("D is 10x100,")
                with c5: st.write("E is 100x2.")
                st.write("How many nanoseconds does it take to calculate P in the **fastest way possible** using only function F?")

    elif level == 'Trung bình':
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns([2, 3])
            with c1:
                st.write('Let $A$ be a 3x3 matrix such that')
                st.latex(r"B = \lim_{n \to \infty} A^n")
                st.write(r"exists. How many **different values** can the **`trace(B)` have for various $A$**")
                options = [r"A. None because $B$ cannot exist", "B. 1", "C. 2", "D. 3", "E. 4", "F. Uncountable infinte", "G. Countably infinte"]
                columns = st.columns(2)
                for idx, res in enumerate(options):
                    col = columns[idx % 2]
                    with col:
                        st.write(res)


elif topic == "Brainteaster":
    if level == "Dễ":
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns([2.5, 3])
            with c1:
                st.write('''
                        - Initially, there are $500$ kilograms of tomatoes. 
                        - By mass, the tomatoes are $99 \\%$ liquid and $1 \\%$ solid. 
                        - Then, some liquid evaporates, and the tomatoes are now $98 \\%$ liquid and $2 \\%$ solid. 
                        
                        How many kilograms evaporated?
                    ''')
            with c2:
                st.write("**:green[Solution]**")

        with st.expander('**:green[Câu 2]**'):
            st.markdown("""
                        There are three containers of pens. One container has red pens, one has blue pens, and one contains both red and blue pens. 
                        Each container is labeled. One is labeled **:red[Red]**, one **:blue[Blue]**, and one **:violet[Red and Blue].**
                        However, none of the containers' labels match the contents, and you want to fix this. 
                        If you are only allowed to sample just one pen from just one of the containers, 
                        what would you do so you can fix the labels on the containers?
                    """)
            options = ["A.  Sample a pen from the container labeled `red`", "B. Sample a pen from the container labeled `red and blue`",
                       "C. Sample a pen from the container labeled `blue`", "D. Sample a pen from any of the three containers", "E. None of the above is sufficient"]
            columns = st.columns(3)
            for idx, option in enumerate(options):
                col = columns[idx % 3]
                with col:
                    st.write(option)

            trig_key = f"see_answer_{level}_{topic}_2"
            see_answer = st.button("Xem lời giải", key=hash(trig_key))

            if see_answer:
                cleft, cright = st.columns([2.5, 6], gap='medium')
                with cleft:
                    st.write(''' 
                            Đầu tiên, ta thấy rằng các nhãn đã cho 
                            - :red[**RR** (Red)] : có thể chứa **:blue[BB]** hoặc **:violet[RB]**
                            - :blue[**BB** (Red)] : có thể chứa **:red[RR]** hoặc **:violet[RB]**
                            - :violet[**RB** (Red & Blue)] : có thể chứa **:blue[BB]** hoặc **:red[RR]**
                            ''')
                with cright:
                    st.write('Ta sẽ bắt đầu từ nhãn **:violet[RB]**, và ta sẽ có 2 kịch bản sau:')
                    c1, c2 = st.columns(2, gap='small')
                    with c1:
                        st.write('''
                                **:green[Kịch bản 1.]** Từ **:violet[RB]** nhận được kết quả là **:red[RR]**
                                - Khi đó, nhãn **:blue[BB]** không thể chứa kết quả **:red[RR]** nên nó phải là **:violet[RB]**
                                - Cuối cùng, nhãn **:red[RR]** chắc chắn phải là **:blue[BB]**
                            ''')
                    with c2:
                        st.write(''' 
                                **:green[Kịch bản 2.]** Từ **:violet[RB]** nhận được kết quả là **:blue[BB]**
                                - Khi đó, nhãn **:red[RR]** không thể chứa kết quả **:blue[BB]** nên nó phải là **:violet[RB]**
                                - Cuối cùng, nhãn **:blue[BB]** chắc chắn phải là **:red[RR]**
                            ''')
                st.success('Vì thế, đáp án đúng phải là $\\boxed{B}$')

        with st.expander('**:green[Câu 3]**'):
            st.write("Let P(n,m) be a property about two integers n and m. If we want to DISPROVE the claim, `There exists an integer n such that P(n,m) is true for all integers m`, then we need to prove that:")
            c1, c2 = st.columns(2)
            with c1:
                st.write("""
                    - A. There exists an integer m such that P(n,m) is false for all integers n.
                    - B. If P(n,m) is true, then n and m are not integers.
                    """)
            with c2:
                st.write("""
                    - C. For every integer n, and every integer m, the property P(n,m) is false.
                    - D. For every integer n, there exists an integer m such that P(n,m) is false.
                    """)

        with st.expander('**:green[Câu 4]**'):
            st.write("If $|a - M| \\leq c$, and $|b - M| \\leq d$, which of the following statements is sufficient to imply that $|a - b| < e$?")
            c1, c2, c3, c4 = st.columns(4)
            with c1: st.write("A. |c - d| < e")
            with c2: st.write("B. |c - d| <= e") 
            with c3: st.write("C. c + d < e")
            with c4: st.write("D. Either d < c + e or c < d + e")

        with st.expander('**:green[Câu 5]**'):
            st.write("Seven people are in an argument, but potentially some or all of them are `liars`. They give the following statements:")
            c1,c2,c3 = st.columns([2,3,2])
            with c1: 
                st.write("- **Bob**: *'No one lies'*. <br><li> **Jennifer**: *'No one tells the truth.'* <br><li> **Conrad**: *'Jennifer is not a liar'*.", unsafe_allow_html=True)
            with c2: 
                st.write("- **Tom**: *'Conrad and Sherry always lie at the same time.'* <br><li> **Sherry**: *'Danny never lies.'*", unsafe_allow_html=True)
            with c3: 
                st.write("- **Danny**: *'Sherry is a liar.'* <br><li> **Adam**: *'Danny sometimes lies.'*", unsafe_allow_html=True)

    elif level == 'Trung bình':
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns([1, 3])
            with c1:
                st.write('How many times a day do the :green[hour] and :red[minute hands] of an :blue[analog clock] form a :orange[right angle]?')
                trig_key = f"see_answer_{level}_{topic}_1"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))

        with st.expander('**:green[Câu 2]**'):
            st.write("If **WHITE**=000, **RED**=101, **BLUE**=110, and **PURPLE**=100, then what three-digit string corresponds to **YELLOW**?")

elif topic == 'Dãy & chuỗi số':
    if level == 'Dễ':
        with st.expander('**:green[Câu 1]**'):
            st.write('Xác định tính hội tụ của chuỗi sau:')
            st.write('$\\qquad \\qquad \\displaystyle \\sum_{n=1}^{\\infty} n^{-2} \\sin \\dfrac{(2n+1) \\pi}{2}$')

        with st.expander('**:green[Câu 2]**'):
            st.write('Xác định tính hội tụ của chuỗi sau:')
            st.write('$\\qquad \\qquad \\displaystyle \\sum_{n=1}^{\\infty} \\dfrac{1}{\\sqrt{n + \\sqrt{n^2 - 1}}}$')
            st.write('và tính tổng chuỗi (nếu có).')

    elif level == 'Trung bình':
        with st.expander('**:green[Câu 1]**'):
            st.write('Xác định tính hội tụ của chuỗi sau:')
            st.write('$\\qquad \\qquad \\displaystyle \\sum_{n=1}^{\\infty} n^{-1} \\sin \\dfrac{(2n+1) \\pi}{2}$')

        with st.expander('**:green[Câu 2]**'):
            st.write('Xác định tính hội tụ của chuỗi sau:')
            st.write('$\\qquad \\qquad \\displaystyle \\sum_{n=1}^{\\infty} \\dfrac{2^{-n}}{n(n + 1)}$')
            st.write('và tính tổng chuỗi (nếu có).')

    elif level == 'Khó':
        with st.expander('**:green[Câu 1]**'):
            st.write('Cho $\\theta \\in \\mathbb{R}$; xác định tính hội tụ của chuỗi sau và tính tổng chuỗi (nếu có):')
            st.write('$\\qquad \\qquad \\displaystyle \\sum_{n=0}^{\\infty} \\dfrac{\\cos n \\theta}{n !}$')

elif topic == 'ODE & PDE':
    if level == 'Dễ':
        with st.expander('**:green[Câu 1]**'):
            st.write("Giải PTVP sau:")
            st.write("$\\qquad f^{''} - 3 f^{'} + 2 f = 0$")
            st.write("biết rằng $f(0) = 0$ và $f'(0) = 2$")

    elif level == 'Trung bình':
        with st.expander('**:green[Câu 1]**'):
            st.write("Giải PTVP sau:")
            st.write("$\\qquad f^{''} - 2 f^{'} + f = \\sin x$")
            st.write("biết rằng $f(0) = 0$ và $f'(0) = 2$")

    if level == 'Khó':
        with st.expander('**:green[Câu 1]**'):
            st.write("Giải PTVP sau:")
            st.write("$\\qquad y^{'} = 5y + e^{-2x} y^{-2}$")
            st.write("biết rằng $y(0) = 2$")

elif topic == 'Vi Tích phân':
    if level == 'Dễ':
        with st.expander('**:green[Câu 1]**'):
            st.write('Tính')
            st.write('$\\qquad \\displaystyle \\int_0^{\\pi / 2} \\left( x \\sin x + x^2 \\cos x \\right) dx$')

        with st.expander('**:green[Câu 2]**'):
            st.write('Tính')
            st.write('$\\qquad \\displaystyle \\dfrac{d}{dx} \\left( x^{x^x} \\right)$')

        with st.expander('**:green[Câu 3]**'):
            st.write('Tính')
            st.write('$\\qquad \\displaystyle \\int_0^{\\pi / 4} \\log (1 + \\tan x) dx$')

        with st.expander('**:green[Câu 4]**'):
            st.write('Tính')
            st.write('$\\qquad \\qquad \\quad \\displaystyle \\iint_{D} \\left( x + 2y \\right) dx dy$')
            st.write('trong đó')
            st.write('$\\quad D = \\lbrace (x,y) \\in \\mathbb{R}^2 : x > 0, \\; y > 0 \\; x + y < 3 \\rbrace$')

        with st.expander('**:green[Câu 5]**'):
            st.write('Tính')
            st.write('$\\qquad \\quad \\displaystyle \\iint_{D} \\left( x^2 + y^2 \\right) dx dy$')
            st.write('trong đó')
            st.write('$\\qquad D = \\lbrace (x,y) \\in \\mathbb{R}^2 : x^2 + y^2 < 1 \\rbrace$')

    elif level == 'Trung bình':
        with st.expander('**:green[Câu 1]**'):
            st.write('Tính')
            st.write('$\\qquad \\displaystyle \\int_0^{1} \\left( e^{x + x^2} + e^{x + \\sqrt{x}} \\right) dx$')

        with st.expander('**:green[Câu 2]**'):
            st.write('Tính đạo hàm của $\\ln(\\tan x)$ theo $\\sin^{-1} \\left( e^x \\right)$')

        with st.expander('**:green[Câu 3]**'):
            c1, c2 = st.columns([1, 3])
            with c1:
                st.write("Tính $z^{'}_x$ và $z^{'}_y$, biết rằng $z = z(x, y)$ thỏa")
                st.latex('xyz = \\cos(x + y + z)')

    elif level == 'Khó':
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns([2, 5.2], gap='medium')
            with c1:
                st.write("A `cube of ice` **melts without changing shape** at `uniform rate` 4cm3/min. Find the rate of change of the surface area of the cube when the volume is 125 cm3.")

        with st.expander('**:green[Câu 2]**'):
            st.write('Tính')
            st.write('$\\qquad \\displaystyle \\int_0^{\\pi/2} \\dfrac{\\sin^n x}{\\sin^n x + \\cos^n x} dx$')

        with st.expander('**:green[Câu 3]**'):
            c1, c2 = st.columns([2, 5.2], gap='medium')
            with c1:
                st.write("One morning, in Springfield, somewhere in the US, it started snowing at a heavy but constant rate. Homer Simpson had just started his own snowplow business. <br><li> His snowplow started out at 8:00 A.M. At 9:00 A.M. it had gone 2 miles. <br><li> By 10:00 A.M. it had gone 3 miles.", unsafe_allow_html=True)
                st.write("Assuming that the snowplow removes a constant volume of snow per hour, determine the time at which it started snowing")

elif topic == 'Game theory':
    if level == 'Dễ':
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns([1, 3])
            with c1:
                st.write('''
                        Cho một đống đá có $n$ viên, và có 2 người chơi là $A$ và $B$, luật chơi như sau
                        - Mỗi lượt, mỗi người chơi được quyền lấy $1, 2$ hoặc $3$ cục đá từ đống đá đã cho
                        - Người bốc viên đá cuối cùng trong đống sẽ là người chiến thắng
                        - $A$ là người chơi trước

                        Hãy thiết kế chiến lược chơi tối ưu cho $A$
                    ''')

elif topic == 'Set theory & Modulo':
    if level == 'Dễ':
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns([3, 2.5], gap='medium')
            with c1:
                st.write("Let <br><li> A be the set of all odd integers from 1 to 2023 (inclusive) <br><li> B ..........................even....................... 2 to 2024 (inclusive)", unsafe_allow_html=True)
                st.write("We can either take a number a from A or alternative a number b from B, in order for the two sets A and B to have the same average. What are the values of a and b?")
                options = ["A. (1, 2024)", "B. (1013, 1012)", "C. (2023, 2024)", "D. (2023, 2)", "E. (1, 2)", "F. There are no such a, b", "G. You can take any a, b"]
                columns = st.columns([2,3,3,2])
                for idx, res in enumerate(options):
                    col = columns[idx % 4]
                    with col:
                        st.write(res)

        with st.expander('**:green[Câu 2]**'):
            c1, c2 = st.columns([2.5, 3], gap='medium')
            with c1:
                st.write(''' 
                        Let $D(M)$ be the set of all decimal integers that can be created from the digits of $M$. 
                        
                        For example 

                            D(2024) = {
                                2, 0, 4,
                                20, 22, 24, 40, 42,
                                202, 220, 204, 240, 224, 242,
                                2024, 2042, 2240, 2204, 2420, 2402, 4022, 4202, 4220
                              }
                        ''')
                st.write("What is the largest number $M$, such that none of its $D(M)$ number are divisible by $9$")

        with st.expander('**:green[Câu 3]**'):
            c1, c2 = st.columns([2.5, 3], gap='medium')
            with c1:
                st.write("""
                            **Permutations** 

                            How many 8-digit positive integers satisfy the following two conditions 
                            - (1) It consists of exactly 2 digits for each 1, 2, 3 and 4 
                            - (2) Any two adjacent digits in it must be different

                            Example
                            - **:blue[14123432]** is valid
                            - **:red[12344321]** is invalid
                        """, unsafe_allow_html=True)

    elif level == 'Trung bình':
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns([1, 4])
            with c1:
                st.write('Tìm $x \\in \\mathbb{Z}$ sao cho')
                st.latex('23 x \\, = \\, 5 \\qquad (\\text{mod } 17)')

elif topic == 'Giải tích phức':
    if level == 'Dễ':
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns([1, 3])
            with c1:
                st.write('Tìm giá trị $n \\in \\mathbb{N}$ nhỏ nhất để')
                st.latex('\\left( \\dfrac{\\sqrt{3} + i }{ \\sqrt{3} - i} \\right)^n = 1')

    elif level == 'Trung bình':
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns([1, 4])
            with c1:
                st.write('Tính $\\displaystyle \\int_{-\\infty}^{\\infty} \\dfrac{\\cos x}{x^2 + 1} dx$')

        with st.expander('**:green[Câu 2]**'):
            c1, c2 = st.columns([1, 4])
            with c1:
                st.write('Tính $\\displaystyle \\int_0^{\\infty} \\dfrac{x \\sin x}{x^2 + 4} dx$')
