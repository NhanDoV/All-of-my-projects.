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
    /* 1. FIX FONT SIZE: st.write() / markdown */
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li {
        font-size: 13px !important;
        line-height: 1.4 !important;
    }

    /* 2. FIX FONT SIZE: st.latex() */
    .katex {
        font-size: 14px !important;
    }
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

    /* 4. FIX FONT SIZE: st.code() + ``` code block trong markdown */
    [data-testid="stCode"] code,
    [data-testid="stCode"] pre,
    [data-testid="stMarkdownContainer"] code,
    [data-testid="stMarkdownContainer"] pre {
        font-size: 11px !important;   /* ← chỉnh size ở đây */
        line-height: 1.4 !important;
    }

    /* (tuỳ chọn) chỉ code block lớn, không ảnh hưởng inline `code` */
    [data-testid="stCode"] code,
    [data-testid="stMarkdownContainer"] pre code {
        font-size: 11px !important;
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
            c1, c2 = st.columns([1.2, 3], gap='medium')
            with c1:
                st.write('''
                        An old book has all pages numbered, starting from 1. One page was completely torn off, so the sum off all page number becomes 757. 

                        How many pages are there in this book?
                        ''')
                trig_key = f"see_answer_{level}_{topic}_1"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    st.write('**:green[SOLUTION]**')
                    st.write(r"- Let $N$ is the number of pages in this book, then total number of pages is $\dfrac{N \cdot (N+1)}{2}$")
                    with c2:
                        st.write(r"- Suppose the page that was missed is $K, K-1$ then $K \in [2, N]$ and")
                        st.latex(r" \dfrac{N \cdot (N+1)}{2} - (K + K - 1) \, = \, 757 ")
                        st.write(r"Hence, we need to find the minimum integer $N$ such that")
                        st.latex(r" \dfrac{N \cdot (N+1)}{2} \, > \, 757 \; \Rightarrow \; N_{\min} = 39 ")
                        st.success("Since the book has all pages numbered, starting from 1; hence the number of pages must be even, hence there are total **40 pages**")

        with st.expander("**:green[Câu 2]**"):
            st.write('Từ bốn số $6,7,8,9$; hãy tìm cặp số có $2$ chữ số khác nhau sao cho tích đó là lớn nhất')
            st.write('--------')
            c1, c2 = st.columns([0.8, 2.88], gap='large')
            with c1:
                trig_key = f"see_answer_{level}_{topic}_2"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    st.write('''
                                **:green[SOLUTION]**

                                $\\quad$ Để tích của hai số có hai chữ số đạt giá trị lớn nhất, ta ưu tiên chọn hai chữ số lớn nhất là 
                                $9$ và $8$ làm chữ số **:blue[hàng chục]**.
                            ''')
                    with c2:
                        cleft, cright = st.columns([2, 3], gap='medium')
                        with cleft:
                            st.write('Do đó, hai số cần tìm có dạng:')
                            st.write(r'$\qquad \qquad \begin{cases} \; X = \overline{9a} = 90 + a\\[4pt] \; Y = \overline{8b} = 80 + b \end{cases}$')
                            st.write(r'trong đó $a, b \in \lbrace 6, 7 \rbrace$')
                            st.write('- Nếu sử dụng phương pháp vét cạn ngay lúc này ta sẽ nhận được cặp số cần tìm là:')
                            st.write(r'$\qquad \qquad \qquad \color{Green} \boxed{X=96} \;$ và $\; \color{Green} \boxed{Y=87}$')
                        with cright:
                            st.write('- Còn nếu **:red[điên rồ]** hơn (không muốn dò tìm so sánh), lưu ý rằng mục đích của chúng ta là xác định')
                            st.write(r'$\qquad \qquad \qquad \displaystyle \argmax_{a, b \in \lbrace 6, 7 \rbrace } \; (X \cdot Y) = (7200 + ab) + \argmax_{a, b \in \lbrace 6, 7 \rbrace } \; (90b + 80a)$')
                            st.write(r'$\qquad$ Như vậy, điều này tương đương với tìm $a, b$ sao cho')
                            st.write(r'$\qquad \qquad \qquad \qquad \qquad \qquad \qquad (90a + 80b) \to \max$')
                            st.write(r'$\qquad$ Do đó, $a$ phải đạt giá trị lớn nhất trong tập giá trị còn lại nên $\boxed{a = 7, \; b = 6}$')

        with st.expander('**:green[Câu 3]**'):
            c1, c2 = st.columns([1, 3], gap='medium')
            with c1:
                st.write("""
                            A pedestrian starts walking from town A to town B. At the same time, another pedestrian starts walking from town B to town A. 
                            
                            They pass each other at noon and continue on their paths. One of them arrives at 4 PM, the other at 9 PM. 
                            
                            How many hours had each walked before passing each other?
                        """,
                        unsafe_allow_html=True)
                trig_key = f"see_answer_{level}_{topic}_3"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    with c2:
                        st.write('**:green[SOLUTION]**')
                        cleft, cright = st.columns([2.1, 1])
                        with cleft:
                            st.write(r"""
                                        Let 
                                        - $v_A, v_B$ be the velocities of the persons departing from towns A and B, respectively.
                                        - $t$ be the time interval from when both people start until they meet at noon (12:00) at some place, denoted $C$
                                    """)
                            st.write("Then")
                            st.latex(r" \left. \begin{array}{ccl} s_{AC} &=& v_A \cdot t &=& 4 v_B \\ s_{BC} &=& 9 \cdot v_A &=& t \cdot v_B \end{array} \right\rbrace \quad \Rightarrow \quad t = 6 ")
                        with cright:
                            img_path = Path(__file__).parent / "assets" / "zMultp/easy" / f"pic_03.png"
                            if img_path.exists():
                                st.image(img_path)
                            st.success("So, the starting time is at **6:00**")

        with st.expander('**:green[Câu 4]**'):
            c1, c2 = st.columns([6, 1], gap='medium')
            with c1:
                st.write("""
                            Two boats are crossing the river from opposite sides. 
                            - When they first meet, they are 720 feet from the near shore.
                            - When they reach the opposite shores, they stop for 10 minutes and cross the river again, but this time they meet 400 ft from the far shore. 

                            How wide is the river?

                            -------
                        """, unsafe_allow_html=True)
            with c2:
                st.write('')
                st.write('')
                trig_key = f"see_answer_{level}_{topic}_4"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
            if see_answer:
                cleft, cright, _ = st.columns([1.2, 1.8, 0.1], gap='medium')
                with cleft:
                    st.write(r""" 
                                **:green[SOLUTION]**
                                
                                Let
                                - $d$ is the width of the river
                                - $t_1$ is the time that 2 boats meet in the first time
                                - $v_A, v_B$ is the speed of boat which started from A, B in the first time respectively
                            """)
                    img_path = Path(__file__).parent / "assets" / "zMultp/easy" / f"pic_04.png"
                    if img_path.exists():
                        st.image(img_path)                    
                with cright:
                    st.write("Then")
                    st.write(r"$\qquad \qquad \qquad \qquad \qquad \qquad \qquad t_1 = \dfrac{720}{v_A} = \dfrac{d - 720}{v_B} \quad \Rightarrow \quad \dfrac{v_A}{v_B} \, = \, \dfrac{d}{d - 720}$")
                    st.write("Since they reach the opposite shores, they stop for 10 minutes and cross the river again, but this time they meet 400 ft from the far shore, then")
                    st.latex(r" \left\lbrace \begin{array}{l} \left\lbrace \begin{array}{ccl}  t_{2, A} &=& \dfrac{d}{v_A} + 10 + \dfrac{400}{v_A} &=& 10 + \dfrac{400 + d}{v_A} \\[9pt] t_{2, B} &=& \dfrac{d}{v_B} + 10 + \dfrac{d - 400}{v_B} &=& 10 + \dfrac{2d - 400}{v_B} \end{array} \right. \\[6pt] \quad t_{2,A} \quad = \quad t_{2, B} \end{array} \right. \quad \Rightarrow \quad \frac{v_A}{v_B} = \frac{d+400}{2d-400} ")
                    st.success(r"Therefore, the width of the river is $1280$ ft.")

        with st.expander('**:green[Câu 5]**'):
            c1, c2 = st.columns([1, 4], gap='medium')
            with c1:
                st.write("What is the `minimal natural number` that ends with digit 4 such that moving its last digit to the first position (i.e. 1234 => 4123) increases it exactly `fourfold`?")
                trig_key = f"see_answer_{level}_{topic}_5"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    with c2:
                        st.write('**:green[SOLUTION]**')
                        cleft, cright = st.columns([7, 8])
                        with cleft:
                            st.write("Denote that:")
                            st.write(r"- $N$ is the `smallest number` that we want to find")
                            st.write(r"- $x$ is the number formed by all digits of $N$ except the `last digit 4`")
                            st.write(r"- $M$ is the number which be changed the `last digit (4)`")
                            st.write(r"- $k$ is is the number of digits in $x$")
                        with cright:
                            st.write("Then we have these following relations:")
                            st.write(r"$\qquad \left \lbrace \begin{array}{c} N &=& 10 x + 4 \\ M &=& 4 N &=& 4 \cdot 10^k + x \end{array} \right. \; \Rightarrow \; 39 x = 4*10^k - 16$")
                            st.write(r"By arguments of the smallest-number, we will find the smallest $k$ such that satisfied the modulo of $39$, and we found $k = 5$, which implies that")
                            st.write(r'$\qquad \qquad \qquad \qquad \qquad x = (4*10^5 - 16)/39 = 10256$')
                            st.success(r"Therefore $N = 102564$")

        with st.expander('**:green[Câu 6]**'):
            c1, c2 = st.columns([1.21, 4.11], gap='large')
            with c1:
                st.write("Find all possible 2 positive integers $a, b$ such that")
                st.write(r'$\qquad \quad \qquad \dfrac{1}{a} \, + \, \dfrac{1}{b} \; = \; \dfrac{1}{17}$')
                _, c, _ = st.columns([1,2,1], gap='medium')
                with c:
                    trig_key = f"see_answer_{level}_{topic}_6"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                if see_answer:
                    st.write("**:green[SOLUTION]**")
                    cleft, _, cright = st.columns([2.88, 0.2, 4.5])
                    with cleft:
                        st.write("We have")
                        st.write(r"$\qquad \quad \begin{array}{rllc} & \quad \dfrac{1}{a} \; + \; \dfrac{1}{b} &=& \dfrac{1}{17} \\[12pt] \Rightarrow & 17(a \, + \, b) \; - \; ab &=& 0 \\[12pt] \Rightarrow & (a - 17) \cdot (b - 17) &=& 289 \end{array}$")
                        st.write("Moreover, $289$ is a perfect square, which $3$ positive divisors are: $1, 17, 289$")
                    with cright:
                        st.write(r"Since $a, b$ are positive integers, so")
                        st.latex(r"\left[ \; \begin{array}{l} (a-17) = \; 1 & , & b - 17 = 289 \\[6pt] (a-17) = \, 17 & , & b - 17 = \, 17 \\[6pt] (a-17) = 289 & , & b - 17 = \; 1  \end{array} \right. \; \; \Rightarrow \; \left[ \; \begin{array}{l} (a, b) &=& (18, 306) \\[6pt] (a, b) &=& (34, 34) \\[6pt] (a, b) &=& (306, 18) \end{array} \right.")
                        st.success(r"Therefore, the possible solutions are $\lbrace (18, 306), (34, 34), (306, 18) \rbrace$")

        with st.expander('**:green[Câu 7]**'):
            c1, c2 = st.columns([1.21, 4.11], gap='small')
            with c1:
                st.write("""
                            One lap of a racetrack is a mile long. A car drives round it with an average speed 30 mph (mile per hour) 
                            - 1) How fast would it have to go on a second lap to have an average speed for the two laps of 60 mph 
                            - 2) If the car has a top speed at 120 mph, then what is the fastest average speed that can be attained
                        """, 
                     unsafe_allow_html=True)
                _, c, _ = st.columns([1,2,1], gap='medium')
                with c:
                    st.write("")
                    trig_key = f"see_answer_{level}_{topic}_7"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                if see_answer:
                    cleft, _, cright, _ = st.columns([1.6, 0.1, 2, 0.1])
                    with cleft:
                        img_path = Path(__file__).parent / "assets" / "zMultp/easy" / f"pic_07.png"
                        if img_path.exists():
                            st.image(img_path)
                    with cright:
                        st.write(r"""
                                    **:green[SOLUTION]**

                                    We have $1$ lap = $1$ miles $\Rightarrow$ $2$ lap = $2$ miles 

                                    1) Then 
                                    - To travel $2$ laps at $60$ (mph) takes $\, \dfrac{2}{60} \,$ (hour) $= 2$ minutes
                                    - To travel $1$ laps at $30$ (mph) also takes $\, \dfrac{1}{30} \,$ (hour) $= 2$ minutes

                                    Therefore we have no-time left for the second time

                                    2) Suppose the racer attained $120$ speed at $2$nd lap, then it takes $\dfrac{1}{120}$ (hour) and the total time for $2$ laps is 

                                    $\qquad \qquad \qquad \quad \qquad \dfrac{1}{120} + \dfrac{1}{30} = 2$ minute $30$ seconds $= \dfrac{1}{24}$ (hour) 
                                """)

        with st.expander("**:green[Câu 8]**"):
            c1, c2 = st.columns([1, 3], gap='medium')
            with c1:
                st.write('Tìm $z$ biết rằng')
                st.write(r'$\qquad \quad z \, = \, \dfrac{1}{1 + \dfrac{1}{ 1 + \dfrac{1}{1 + \dfrac{1}{\; \vdots \;}}}}$')
                _, c, _ = st.columns([1,4,1], gap='medium')
                with c:
                    trig_key = f"see_answer_{level}_{topic}_8"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                if see_answer:
                    st.write("**:green[SOLUTION]**")
                    st.write(r'''
                                We have $z > 0$ and

                                $\qquad \quad \begin{array}{rclcc} z &=& \dfrac{1}{1 + \left( \dfrac{1}{ 1 + \tfrac{1}{1 + \tfrac{1}{\; \vdots \;}}} \right) } &=& \quad \dfrac{1}{1 \; + \; z} \end{array}$

                                and hence, the equation becomes

                                $\qquad \qquad \qquad z^2 + z - 1 = 0, \quad z > 0 \quad \Leftrightarrow \quad \boxed{z \; = \; \dfrac{\sqrt{5}-1}{2}}$
                            ''')

    elif level == 'Trung bình':
        with st.expander("**:green[Câu 1]**"):
            c1, c2 = st.columns([1.21, 4.11], gap='large')
            with c1:
                st.write(r"""
                            - A hollow cone of semi-vertical angle arctan( 1 / 2) is fixed vertex-downwards with its axis vertical 
                            and is being filled with water at a constant rate $k$. 
                            - A spider which can run at speed $u$ is asleep at the end of a web, hanging at a height $h_0$ vertically 
                            above the vertex. 

                            Find, in terms of $k$ and $h_0$, the minimum value of $u$ that will enable the spider to escape a soaking, 
                            assuming that he starts to run upwards as soon as the water touches his feet.
                        """, 
                        unsafe_allow_html=True)
                _, c, _ = st.columns([1, 2, 1])
                with c:
                    st.write('')
                    trig_key = f"see_answer_{level}_{topic}_1"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
                    st.write('')
            with c2:
                if see_answer:
                    st.write("**:green[SOLUTION]**")
                    cleft, _, cright, _ = st.columns([1.5, 0.1, 1.8, 0.1], gap='medium')
                    with cleft:
                        st.write(r"- Let $R, h$ be radius and height of the cone respectively, then we have")
                        st.write(r"$\qquad \qquad \dfrac{R}{h} \, = \, \tan \theta \, = \, \dfrac{1}{2} \; \Rightarrow \; R = \dfrac{h}{2}$")

                        img_path = Path(__file__).parent / "assets" / "zMultp/medium" / f"pic_01.png"
                        if img_path.exists():
                            st.image(img_path)

                    with cright:
                        st.write(r"- Also we have the volumn")
                        st.write(r"$\qquad \qquad \qquad \qquad \qquad \qquad V = \dfrac{1}{3} \cdot \pi R^2 \, h = \dfrac{\pi h^3}{12}$")
                        st.write("and hence")
                        st.write(r"$\qquad \qquad \qquad \qquad \qquad \qquad \quad \dfrac{dV}{dt} \, = \, \dfrac{\pi h^2}{4} \cdot \dfrac{dh}{dt}$")
                        st.write(r"- Since the water filled at a constant $k$ hence $k = \dfrac{dV}{dt}$, so")
                        st.write(r"$\qquad \qquad \qquad \qquad \qquad \qquad \qquad \dfrac{dh}{dt} \, = \, \dfrac{4k}{\pi h^2}$")
                        st.write(r"To escape the cone at the initial height $h_0$, the minimum value of speed $u$ must be")
                        st.write(r"$\qquad \qquad \qquad \qquad \qquad \qquad u_0 \; \geq \; \left. \dfrac{dh}{dt} \right|_{h_0} \; = \; \dfrac{4k}{\pi h_0^2}.$")

        with st.expander("**:green[Câu 2]**"):
            c1, c2 = st.columns([1, 3], gap='medium')
            with c1:
                st.write('Bẻ một que diêm thành 3 đoạn, tính xác suất để 3 đoạn này lập thành một tam giác')

        with st.expander("**:green[Câu 3]**"):
            c1, _, c2, _ = st.columns([2, 1, 3, 2], gap='medium')
            with c1:
                st.write('What are the last 4 digits of 2015^(2013^2014)?')
            with c2:
                trig_key = f"see_answer_{level}_{topic}_3"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
            if see_answer:
                st.write("**:green[SOLUTION]**")
                cleft, _, cright, _ = st.columns([5, 0.5, 7, 0.2])
                with cleft:
                    st.write("**GOAL**. Find")
                    st.write(r"$\qquad \qquad \qquad \qquad \quad 2015^k \text{ mod } 10000, \quad \text{where } k = 2013^{2014}$")
                    st.write("- Firstly, we have")
                    st.write(r"$\quad \begin{array}{ccl} 2015^k &=& \left( 2000 + 15 \right)^k \\ &=& \displaystyle \sum_{j=0}^k \binom{k}{j} \left( 2000^j \right) \cdot \left( 15^{k-j} \right) \\ &=& 2000^k \, + \, k \cdot \left( 2000^{k-1} \right) \cdot (15) + \ldots + 2000 k \cdot 15^{k-1} + 15^k \\ &=& \underset{\text{divisible to 10,000 for all } k \geq 2}{\underbrace{2000^k \, + \, \left[ 15 \cdot 2000^{k-1} \right] k \, + \, \ldots \, +\left[ 2000 \cdot 15^{k-1} \right] k}} \, + \, 15^k \end{array}$")
                    st.write("Hence")
                    st.write(r"$\qquad \qquad \quad \qquad \;\; 2015^k \text{ mod } 10000 \; = \; 15^k \text{ mod } 10000$")
                    st.write("- Beside that,")
                    st.write(r"$\qquad \quad \qquad \quad \qquad 10000 = 2^4 \cdot 5^k, \;$ and $\; 15^k = 3^k \cdot 5^k$")
                with cright:
                    st.write('So,')
                    st.write(r"$\qquad \qquad \quad \quad \begin{array}{rccl} \left( 15^k \right) \text{ mod } \left( 10^4 \right) &=& \left( 3^k \cdot 5^{k-4} \right) \text{ mod } 16 , \qquad \forall k > 5 \end{array}$")
                    st.write(r"- **Now, we can conclude that the last 4 digits of $2015^𝑘$ depend only on the last 4 digits of $15^k$ for all $k \geq 5$**")
                    st.write("Indeed, we have")
                    st.latex(r" \begin{array}{rrrrrrr} 15^1 &=& \textbf{15} &, & 15^5 &=& 75\textbf{9375}\\ 15^2 &=& \textbf{225} &, & 15^6 &=& 1139\textbf{0625} \\ 15^3 &=& \textbf{3375} &, & 15^7 &=& 17085\textbf{9375} \\ 15^4 &=& 5\textbf{0625} &, & 15^8 &=& 256289\textbf{0625}\\ \end{array} ")
                    st.write(r"So, the last 4 digits in $15^k$ will be depent on $k$ is **odd** or **even** for all $k \geq 5$. And this is easy to see that")
                    st.latex(r" k \, = \, 2013^{2014} \text{ is an odd }")
                    st.success(r" Therefore, the last 4 digits of `2015^(2013^2014)` is equal to the last 4 digits in $15^5 \% 4 = 9375$")

        with st.expander("**:green[Câu 4]**"):
            c1, c2 = st.columns([1.21, 4.11], gap='large')
            with c1:
                st.write('What is the 100 th digit to the right of the decimal point in the decimal representation of') 
                st.write(r'$\qquad \qquad$( 1 + sqrt 2 )^3000')
                _, c, _ = st.columns([1,2,1], gap='medium')
                with c:
                    trig_key = f"see_answer_{level}_{topic}_4"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                if see_answer:
                    cleft, _, cright, _ = st.columns([5.5, 0.3, 5, 0.1])
                    with cleft:
                        st.write("**:green[SOLUTION]**")
                        st.write('We have')
                        st.write(r"$\qquad \begin{array}{rcl} \left( \sqrt{a} \, + \, 1 \right)^n + \left( \sqrt{a} \, - \, 1 \right)^n &=& \displaystyle \sum_{k=0}^n C_n^k \cdot \left[ 1 + (-1)^k \right] \cdot a^{k/2} \\[12pt] &=& \displaystyle 2 \, \sum_{k=2i}^{2i \leq n} C_n^k \, a^{k/2} \end{array}$")
                        st.write('since')
                        st.write(r"$\qquad \qquad \qquad 1 \, + \, (-1)^k \; = \; \begin{cases} \, 0 \quad \forall k=2i+1 \\[3pt] \, 2 \quad \forall k=2i \end{cases}$")
                    with cright:
                        st.write(r'Now, let $a=2$ and $n=3000$, we obtain')
                        st.write(r"$\qquad \quad \underset{A}{\underbrace{\left( \sqrt{2} \, + \, 1 \right)^{3000}}} \; + \; \underset{B}{\underbrace{\left( \sqrt{2} \, - \, 1 \right)^{3000}}} \; = \; \displaystyle 2 \, \sum_{i=0}^{1500} C_{3000}^{2i} \, 2^{i}$")
                        st.write(r"""
                                    We have
                                    - The RHS (right hand side) is an integer.
                                    - $B$ tends to $0$, with **decimal from the $100$th term onwards** like

                                    $\qquad \qquad \qquad B \; = \; \underset{\text{from 1st - 100th  digits}}{\underbrace{0.000\ldots00}} \text{xxx}$

                                    Hence, the 100th digits (in decimal term) must be $9$
                                """)

        with st.expander("**:green[Câu 5]**"):
            c1, c2 = st.columns([1.21, 4.11], gap='medium')
            with c1:
                st.write("How many digits would the 2023^(4^5) have in decimal system?")
                st.write('')
                _, c, _ = st.columns([1,2,1], gap='medium')
                with c:
                    trig_key = f"see_answer_{level}_{topic}_5"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                if see_answer:
                    st.write('**:green[SOLUTION]**')
                    st.write(r"- Generally, for any positive integer $N$ then the number of digits from any $X^N$ will be determinated by logarithm to the base 10, that meant $X^N$ has:")
                    st.write(r"$\qquad \qquad \qquad \qquad \qquad \qquad \qquad \qquad \qquad \qquad \qquad N \cdot (\log_{10} X) \;\;$ digits")
                    st.write(r"- Now, back to our question, for $X = 2023$ and $N = 4^5$, we have $ 4^5 \cdot \log_{10} 2023 \approx 3385.56 $ digits")

        with st.expander("**:green[Câu 6 (Infinite sequence)]**"):
            c1, c2 = st.columns([1, 3], gap='medium')
            with c1:
                st.write("""
                            If 
                            
                            $\\qquad x \\wedge  x \\wedge x \\wedge x \\wedge x \\ldots = 2$ , 
                            
                            where 
                            
                            $\\qquad \\qquad x \\wedge y = x^y$, 
                            
                            what is $x$ ?
                        """)
                _, c, _ = st.columns([1,2,1], gap='medium')
                with c:
                    trig_key = f"see_answer_{level}_{topic}_6"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                if see_answer:
                    st.write('**:green[SOLUTION]**')
                    st.write("We have")
                    st.write(r"$\qquad \qquad \qquad \qquad \qquad \qquad \displaystyle \lim_{n \to \infty} \; \underset{n \; \text{ terms}}{\underbrace{x \wedge x \wedge \ldots \wedge x}} \; = \; \lim_{n \to \infty} \; x \wedge \underset{(n-1) \; \text{ terms}}{\underbrace{\left( x \wedge \ldots \wedge x \right)}} \; = \; 2$")
                    st.write(r"In other words, as $n \to \infty$, adding or minus one $x \wedge \;$ should yield the same result. Hence")
                    st.write(r"$\qquad \qquad \qquad 2 \; = \; x \wedge  x \wedge x \wedge x \wedge x \wedge \ldots \; = \; x \wedge  \left( x \wedge x \wedge x \wedge x \wedge \ldots \right) \; = \; x \wedge 2 \; = \; x^2 \quad \Rightarrow \quad \boxed{x = \sqrt{2}}$")

    # tương tự cho các level khác
    elif level == 'Khó':
        with st.expander("**:green[Câu 1]**"):
            c1, c2 = st.columns([1.21, 4.11], gap='medium')
            with c1:
                st.write("""
                            We cut the zero-one interval into $4$ parts by selecting $3$ seperator points, uniformly and independently 
                            from the zero-one interval. 
                            
                            What is the probability that the $4$ segments can formed a :blue[quadrilateral]
                        """, 
                         unsafe_allow_html=True)
                _, c, _ = st.columns([1,2,1], gap='medium')
                with c:
                    trig_key = f"see_answer_{level}_{topic}_1"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    st.write('**:green[SOLUTION]**')
                    img_path = Path(__file__).parent / "assets" / "zMultp/hard" / f"pic_01.png"
                    if img_path.exists():
                        st.image(img_path)
                    with c2:                        
                        cleft, _, cright, _ = st.columns([2.88, 0.1, 3.9, 0.1], gap='small')
                        with cleft:
                            st.write(r"We suppose length of the stick is $1$ and $x, y, z$ are 3 first segments, so the last one will have length $1 - (x+y+z)$, and")
                            st.write("- For sample-space, we have")
                            st.latex(r" \Omega = \lbrace (x, y,z) : 0 < x, y,z < 1, \; 0 < x+y+z < 1 \rbrace ")
                            st.write("- For the `feasible region`, ")
                            st.latex(r"\left\lbrace \begin{array}{ccl}  x & < & y + z + \left[ 1 - (x+y+z) \right] \\ y & < & x + z + \left[ 1 - (x+y+z) \right] \\ z & < & x + y + \left[ 1 - (x+y+z) \right] \\ 1 - (x+y+z)  & < & x + y + z \end{array}\right.")
                            st.write('which implies')
                            st.write(r'$\qquad \qquad \qquad \Rightarrow \; \left\lbrace \begin{array}{l} \; x, y, z & < & \dfrac{1}{2} \\ \\ \; x + y + z & > & \dfrac{1}{2} \end{array} \right.$')
                        with cright:
                            st.write(r"Now, we denote this region is $\mathcal{A}$, and we see that its **complement** is disjoint-union of 4 regions")
                            st.latex(r" \begin{array}{ccl} \Omega \backslash \mathcal{A} &=& \left\lbrace x\in \Omega : x >\frac{1}{2} \right\rbrace \wedge \left\lbrace y \in \Omega : y >\frac{1}{2} \right\rbrace \wedge \left\lbrace z \in \Omega : z >\frac{1}{2} \right\rbrace \\ \\ & & \quad \wedge \left\lbrace (x,y,z) \in \Omega : x+y+z < \frac{1}{2} \right\rbrace \end{array} ")
                            st.write(r"- Moreover, each of the above blocks also forms a right tetrahedron similar to the sample space $\Omega$, but with edges only half as long; therefore, each block has a volume exactly equal to $1/8$ of the sample space.")
                            st.write("The **probability of forming a quadrilateral from a given line segment when it is folded at 3 points to create 4 segments** is equal to the ratio")
                            st.latex(r"\boxed{\dfrac{\vert \mathcal{A} \vert}{ \vert \Omega \vert } = 1 - \dfrac{\vert \Omega \backslash \mathcal{A} \vert}{\vert \Omega \vert} = 1 - \dfrac{4 \cdot \left( \frac{\vert \Omega \vert}{8} \right)}{\vert \Omega \vert} = \dfrac{1}{2} }")

        with st.expander("**:green[Câu 2]**"):
            c1, c2 = st.columns([1.2, 4.11], gap='medium')
            with c1:
                st.write(""" 
                            You are holding two glass balls in a $100$-**:blue[story building]**. 

                            If a ball is thrown out of the window, 
                            - it will not break if the floor number is less than $X$, and 
                            - it will always break if the floor number is equal to or greater than $X$. 
                            
                            You would like to determine $X$. 
                            
                            What is the strategy that will minimize the number of drops for the worst case scenario?
                        """)
                _, c, _ = st.columns([1,2,1], gap='medium')
                with c:
                    trig_key = f"see_answer_{level}_{topic}_2"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    with c2:
                        cleft, _, cright, _ = st.columns([1.5, 0.1, 1.9, 0.1])
                        with cleft:
                            st.write('**:green[SOLUTION]**')
                            st.write("Suppose that we have a strategy with a maximum of $N$ throws.")
                            img_path = Path(__file__).parent / "assets" / "zMultp/hard" / f"pic_02.png"
                            if img_path.exists():
                                st.image(img_path)
                        with cright:
                            st.write(r"""
                                        - For the first throw of ball one, we can try the $N$-th floor. If the ball breaks, 
                                        we can start to try the :blue[2nd ball] from the first floor and increase the floor 
                                        number by one until the :blue[2nd ball] breaks. At most, there are $N -1$ floors to test. 
                                        So a maximum of $N$ throws are enough to cover all possibilities. 
                                        If the :green[1st ball] thrown out of $N$-th floor does not break, we have $N -1$ throws left. 
                                        This time we can only increase the floor number by $N -1$ for the first ball since 
                                        the second ball can only cover $N - 2$ floors if the first ball breaks. If the first ball 
                                        thrown out of $(2N-1)$ th floor does not break, we have $N - 2$ throws left. So we can only 
                                        increase the floor number by $N - 2$ for the first ball since the second ball can only 
                                        cover $N - 3$ floors if the first ball breaks ...
                                        - Using such logic, we can see that the number of floors that these 2 balls can cover 
                                        with a maximum of N throws is 
                                        
                                        $\qquad \qquad \qquad \quad N + ( N -1) + \ldots + 1 \; = \; N ( N + 1) / 2$ . 
                                        
                                        In order to cover 100 stories, we need to have $N(N + 1)/ 2 \geq 100$. Taking the smallest 
                                        integer, we have $N = 14$.

                                        Basically, we start the first ball on the $14$th floor, if the ball breaks, we can use the 
                                        second ball to try floors $1, 2, \ldots, 13$ with a maximum throws of $14$ (when the $13$th or the $14$th floor is $X$). 
                                        - If the first ball does not break, we will try the first ball on the 

                                        $\qquad \qquad \qquad \qquad \qquad \qquad 14+(14-1)=27$th floor. 
                                        - If it breaks, we can use the second ball to cover floors $15, 16, \ldots, 26$ with a total maximum throws of $14$ as well...
                                    """)

elif topic == 'Option Pricing':
    if level == 'Dễ':
        with st.expander("**:green[Câu 1]**"):
            c1, c2 = st.columns([1, 4], gap='medium')
            with c1:
                st.write(" Given two assets that have expected excess returns of 7 and 4, and given their `expected covariance matrix`:")
                st.latex("\\left[ \\begin{array}{cc} 2 & 1 \\\\ 1 & 1 \\end{array} \\right] ")
                st.write("What is the maximum `expected Sharpe ratio` that you can achieve by combining the two assets into a `portfolio`?")
                st.write('')
                _, c, _ = st.columns([1,2,1])
                with c:
                    trig_key = f"see_answer_{level}_{topic}_1"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))

                if see_answer:
                    with c2:
                        st.write('**:green[SOLUTION]**')
                        cleft, cright = st.columns([2, 3])
                        with cleft:
                            st.write("- Let ")
                            st.latex(r" R(\omega) = \omega X + (1 - \omega) Y \qquad \forall \omega \in (0, 1) ")
                            st.write("where")
                            st.latex(r" \left\lbrace \begin{array}{c} \mathbb{E} \, X = 7 & , & \mathbb{E} \, Y = 4 \\ \text{Var } X = 2 & , & \text{Var } Y = 1 & , & \text{Cov }(X, Y) \, = \, 1  \end{array} \right. ")
                            st.write("- GOAL: `minimize`")
                            st.latex(r" w^{*} = \underset{w \in (0, 1)}{\text{argmin}} \dfrac{\mathbb{E} [ R(\omega) ]}{ \sqrt{\text{Var} [R (\omega)] } } ")
                        with cright:
                            st.write("- We have")
                            st.latex(r" \begin{array}{rcl}  \mathbb{E}(\omega) &=& 4 + 3 \omega \\ \\  \text{Var } R(\omega) &=& \omega^2 \text{Var } X + 2 \omega (1 - \omega) \text{Cov }(X, Y) + (1-\omega)^2 \text{Var } Y \\ &=& 2 \cdot \omega^2 \quad + \quad 2 \, \omega \, (1 - \omega) \quad + \quad (1-\omega)^2 \cdot 2 \\ &=& \omega^2 + 1 \end{array} ")
                            st.write("- Beside that, this is easy to see that ")
                            st.latex(r" f(\omega) := \dfrac{\mathbb{E} [ R(\omega) ]}{ \sqrt{\text{Var} [R (\omega)] } } = \frac{4 + 3 \omega}{\omega^2 + 1} ")
                            st.success(r"attains the maximize equals to $5$ at $\omega = 3/4$")                        

        with st.expander("**:green[Câu 2]**"):
            c1, c2 = st.columns([1, 2.25], gap='medium')
            with c1:
                st.write(''' 
                        Consider a one-period model in which the stock has a value of $100$ units today and either $120$ or $80$ units at the end of the period. 
                        
                        Assume that the risk-free interest rate is zero. 
                        
                        - Compute the price of a call option expiring at the end of the period at the money, that is the strike is also $100$. 
                        - Compute this price in two di↵erent ways, once using risk-neutral valuation and again using a replicating portfolio.
                    ''')

        with st.expander("**:green[Câu 3]**"):
            c1, c2 = st.columns([1, 2.25], gap='medium')
            with c1:
                st.write('''
                            For a given stock, today the stock price is $12$, and the forward price (with expiry at time $T$) is $12$. 
                            - Assume that at time $T$, the stock price can be either $10$ or $20$ (it cannot be any other value). 
                            - Our stock analyst tells us that the real-world probability of the stock going to $20$ is $60 \\%$. 
                            
                            Assuming zero interest rates, what is the price of a call option with strike $15$ on this stock?
                        ''')

        with st.expander("**:green[Câu 4]**"):
            c1, c2 = st.columns([1, 2.25], gap='medium')
            with c1:
                st.write(r'''
                            Consider a one-year European call option on a $100$ shares of stock whose spot price is \$ $94$. Imagine we know 
                            that in one year, the stock price will be either \$ $92$ or \$ $102$, with $50$ \% probability of each.
                            - (a) What is the fair price of the option, if the strike is \$ $95$? Ignore interest rates and dividends.
                            - (b) What if the probability is $25$ \% that the stock price will be \$ $92$ and $75$ \% that it is $102$ \$?
                        ''')

        with st.expander("**:green[Câu 5]**"):
            c1, c2 = st.columns([1, 2.25], gap='medium')
            with c1:
                st.write(''' 
                            - What is the Put-Call parity for European options on non-dividend paying stock? 
                            - Is it valid only in the Black-Scholes framework or is it model independent? 
                            - Derive the Put-Call Parity from first principles assuming constant and 
                            continuously compounded interest rate.
                        ''')

        with st.expander("**:green[Câu 6]**"):
            c1, c2 = st.columns([1, 2.44], gap='medium')
            with c1:
                st.write(r''' 
                            Given the price of a zero coupon bond maturing at $T_1$ (i.e., the price now of risklessly receiving \$ $1$ at time $T_1$), denoted by $B_1^T$, and the price of a zero coupon bond maturing at $T_2$, denoted by $B^T_2$.
                            
                            - What is the implied annual interest rate spanning the period $T_1$ to $T_2$? 
                            - Show that this forward interest rate can be locked in now at no cost by a combination of positions on the above two zero coupon bonds.
                        ''')

    elif level == 'Trung bình':
        with st.expander("**:green[Câu 1]**"):
            c1, c2 = st.columns([1, 2.25], gap='medium')
            with c1:
                st.write(''' 
                            For this question, assume European options with expiry in one years time. Also, recall that “long” means you own the option, “short” means you’ve sold it.
                            
                            Suppose a stock currently trades at $100$. Can you say which of the portfolios is worth more? 
                            
                            - (a) long a call struck at $100$, short two calls at $105$ and long a call at $110$, or, 
                            - (b) long a call struck at $100$, short a call struck at $110$.
                        ''')

        with st.expander("**:green[Câu 2]**"):
            c1, c2 = st.columns([1, 2.44], gap='medium')
            with c1:
                st.write(''' 
                            If $S_t$ follows a geometric Brownian motion with volatility and $S(0) = S_0$ and the prevailing interest rate is $r$, the 
                            value of an option with maturity $T$ and payout $[S_T - K]^{+}$ at time $0$ is

                            $\\qquad \\qquad \\qquad S_0 \\mathcal{N}(d_1) - K e^{-rT} \\mathcal{N}(d_2)$
                        ''')
                st.write('Here $\\mathcal{N}$ denotes c.d.f of a normal distribution, and')
                st.write('$\\qquad \\qquad \\quad \\begin{cases} d_1 = \\dfrac{\\ln \\tfrac{S_0}{K} + \\left( r + \\tfrac{\\sigma^2}{2} \\right) T }{\\sigma \\sqrt{T}} \\\\ \\\\ d_2 = d1 - \\sigma \\sqrt{T} \\end{cases}$')
                st.write('Give a probablilistic interpretation of $\\mathcal{N}(d_1)$.')

        with st.expander("**:green[Câu 3]**"):
            c1, c2 = st.columns([1, 2.44], gap='medium')
            with c1:
                st.write(''' 
                            Consider an “infinite expiry” barrier option. There is an upper barrier at $H$ and a lower barrier at 0. 
                            - If the stock price touches the upper barrier you get a payo↵ of 1 and the trade terminates immediately. 
                            - Likewise if the stock price touches the lower barrier, you get a payoff of $0$ and the trade terminates. 
                            
                            What is the price of the option? (Assume zero interest rates, and any reasonable stock price dynamics.)
                        ''')

        with st.expander("**:green[Câu 4]**"):
            c1, c2 = st.columns([1, 2.25], gap='medium')
            with c1:
                st.write(''' 
                            - What is the fair swap-rate with payments on dates $T_0, T_1, \\dots, T_n$ if the corresponding zero coupon prices are $B_T^0, B_T^1, \\dots, B_T^n$? 
                            - Assume funding at **:blue[LIBOR]**, and the existence of a **day-count function** $\\mathrm{DCF}(t_1, t_2)$, 
                            which computes the fraction of a year over which interest is accrued between a pair of dates $t_1, t_2 \\geq t_1$.
                        ''')

    elif level == 'Khó':
        with st.expander("**:green[Câu 1]**"):
            c1, c2 = st.columns([1, 2.25], gap='medium')
            with c1:
                st.write(''' 
                            Consider a $1 \\times 2$ swaption and a cap. The cap under consideration is a strip of two one year caplets, 
                            - one expiring a year from now, 
                            - the other expiring in two year’s time. 
                            
                            Comment on the Black vol of the swaption relative to the Black vol of the cap under the assumption that forward rates are correlated. Which is higher?
                        ''')

        with st.expander("**:green[Câu 2]**"):
            c1, c2 = st.columns([1, 2.25], gap='medium')
            with c1:
                st.write(''' 
                            Suppose $S_1$ and $S_2$ follow geometric Brownian motions which are instantaneously correlated with positive correlation $\\rho$. 
                            - Price an option that pays off $\\max(S^1_T - S^2_T, 0)$. 
                            - If you are the owner of such an option, are you long or short correlation? Recall that “long correlation” means you benefit from an increase in the value of the correlation, while short means you benefit from a decrease in the value.
                        ''')

    elif level == 'Cực khó':
        with st.expander("**:green[Câu 1]**"):
            c1, c2 = st.columns([1, 2], gap='medium')
            with c1:
                st.write(''' 
                            Suppose the risk-neutral price process of a stock follows $\\begin{cases} dS_t = \\sigma dW_t \\\\ S_0 = 0 \\end{cases}$

                            Price an option at $t = 0$ that pays out 1 at $T$ iff the $S_T \\geq K$ and $S$ touched level $M < 0 < K$ at least once before $T$. **Hint**: Use the ***:blue[Reflection Principle]***
                        ''')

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
                trig_key = f"see_answer_{level}_{topic}_1"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    with c2:
                        st.write("**:green[SOLUTION]**")
                        cleft, cright = st.columns([2, 3], gap='medium')
                        with cleft:
                            st.write('Ý tưởng cơ bản là ta sẽ hoán vị lần lượt các chỉ số')
                            st.write('- $a[3]$ với $a[6]$, và')
                            st.write('- $a[0]$ với $a[5]$')
                            st.success("Do đó ta chỉ cần đúng 2 lượt")
                        with cright:
                            st.write("""
                                        **:blue[Python script]**
                                        ```python
                                        arr = [2,0,2,4,2,0,2,5]

                                        # swap
                                        arr[3], arr[6] = arr[6], arr[3]
                                        arr[0], arr[5] = arr[5], arr[0]

                                        print("Then", arr)
                                        ---------------------
                                        Then [0, 0, 2, 2, 2, 2, 4, 5]
                                        ```
                                    """)

        with st.expander("**:green[Câu 2]**"):
            cquiz, cleft, cright = st.columns([3.5, 3, 4], gap='large')
            with cquiz:
                st.write("""
                            What is the value of the variable sum after the following **:blue[pseudo-code]** runs?

                                    sum = 0
                                    for n in range 1 to 100 (inclusively):
                                        if n is odd:
                                            sum = sum + n
                                        else:
                                            sum = sum - 2
                        """, unsafe_allow_html=True)
                
                trig_key = f"see_answer_{level}_{topic}_2"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    with cleft:
                        st.write("**:green[SOLUTION]**")
                        st.write('Một cách tổng quát,')
                        st.write('$\\qquad S_n = \\begin{cases} n + S_{n-1} \\quad n = 2k+1 \\\\ S_{n-1} - 2 \\quad n=2k \\end{cases}$')
                        st.write('trong đó $S_0 = 0$, thật vậy ta có')
                        c1, c2, c3 = st.columns(3, gap='medium')
                        with c1:
                            st.write("""
                                        - $S_1 = 1$
                                        - $S_2 = -1$
                                        - $S_3 = 2$
                                    """)
                        with c2:
                            st.write("""
                                        - $S_4 = 0$
                                        - $S_5 = 5$
                                        - $S_6 = 3$
                                    """)
                        with c3:
                            st.write("""
                                        - $S_7 = 10$
                                        - $S_8 = 8$
                                        - $S_9 = 17$
                                    """)

                    with cright:
                        st.write('''
                                    Do đó, sau $100$ bước, 
                                    - Với những giá trị $n$ lẻ, bản thân $S_n$ tại những giá trị này tạo thành dãy cấp số cộng 
                                    với công sai (common difference) bằng $2$, nên sau $50$ bước với số hạng đầu $S_1 = 1$
                                    sẽ có giá trị

                                    $\\qquad \\qquad \\dfrac{k}{2} \\cdot \\left( 2 S_1 + (k-1) d \\right) = 2500$

                                    $\\qquad$ trong đó, $k=50, \\; d=2$

                                    - Ngoài ra, có $50$ lần giá trị $S_n$ bị giảm đi $2$ ở những giá trị $n$ chẵn
                                ''')
                        st.success('Như vậy, giá trị của $S = S_{100}$ sẽ là $2500 - 2 \\times 50 = 2400.$')

        with st.expander("**:green[Câu 3]**"):
            c1, c2 = st.columns([0.9, 2.38], gap='large')
            with c1:
                st.write('''
                        What is the value of the variable A after running the following program?

                                A = 0
                                B = 2
                                
                                while (B < 30)

                                    if (B is a prime number) 
                                        A = A + 81
                                    end

                                    B = B + 1

                                end
                        ''')
                trig_key = f"see_answer_{level}_{topic}_3"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    with c2:
                        cleft, _, cright, _ = st.columns([2.88, 0.1, 2.44, 0.1], gap='small')
                        with cleft:
                            st.write("**:green[SOLUTION]**")
                            st.write(r'''
                                        Nhìn vào thuật toán, ý tưởng sẽ tương đương với luồng sau:
                                        - Cho các số chạy từ $B=2$ đến $29$
                                        - Đếm xem có bao nhiêu số nguyên tố
                                        - Cứ mỗi lần xuất hiện số nguyên tố thì giá trị của $A$ được tăng thêm $81$

                                        Dễ dàng thấy được có $n = 10$ số nguyên tố trong khoảng $[2, 29]$, gồm:

                                        $\qquad \qquad \qquad \qquad 2, 3, 5, 7, 11, 13, 17, 19, 23, 29$

                                        Mà giá trị ban đầu của $A = 0$, như vậy sau khi kết thúc chương trình, 
                                        
                                        Do đó:

                                        $\qquad \qquad \qquad \qquad \qquad \boxed{A = n \cdot 81 = 810}$
                                    ''')
                        with cright:
                            st.write(''' 
                                        Ta sẽ mô phỏng nó hoàn toàn với Python với script đầy đủ như sau:
                                        ```python
                                        A = 0
                                        B = 2

                                        def is_prime(n):
                                            if n < 2:
                                                return False
                                            for i in range(2, int(n ** 0.5) + 1):
                                                if n % i == 0:
                                                    return False
                                            return True

                                        while B < 30:
                                            if is_prime(B):
                                                A += 81
                                            B += 1

                                        print(A)
                                        ```
                                    ''')

        with st.expander("**:green[Câu 4]**"):
            c1, c2 = st.columns([1.21, 4.11], gap='large')
            with c1:
                st.write(
                    r'''
                        Let 
                        - A is 1
                        - B is 100
                        - C is 0
                        ```python
                        Loop 10000 times:
                            C is average of A and B
                            If (A is equal to C) or \ 
                                (B is equal to C):
                                Exit Loop
                            Set A to B
                            Set B to C 
                        ```

                        Find the value of A
                    '''
                )
                trig_key = f"see_answer_{level}_{topic}_4"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                if see_answer:
                    cleft, cright = st.columns([3, 2], gap='medium')
                    with cleft:
                        st.write(r"""
                                    **:green[SOLUTION]**

                                    This scripts is equivalent to
                                    - Initially, we have 
                                    
                                    $\qquad \qquad A_0=0, B_0=100$ 

                                    - For each iteration ($n \geq 1$), we compute

                                    $\qquad \qquad C_n = \dfrac{A_n + B_n}{2}$

                                    - Then we assign

                                    $\qquad \qquad \quad \begin{cases} A_{n+1} = B_n \\[3pt] B_{n+1} = C_n \end{cases}$

                                    - The loop stops when $A_n = C_n$ or $B_n = C_n$ (due to floating-point precision).

                                    After a number of iterations, the process terminates with $\boxed{A = 67}$
                                """)

                    with cright:
                        st.write("""
                                    **:blue[Python script]**
                                    ```python
                                    A = 1
                                    B = 100
                                    C = 0

                                    for _ in range(10000):
                                        C = (A + B) / 2
                                        if (A == C) or (B == C):
                                            break
                                        A = B
                                        B = C

                                    print(f"A: {A:.2f}, B: {B:.2f}, C: {C}")
                                    ```
                                """)

        with st.expander("**:green[Câu 5]**"):
            c1, c2 = st.columns([1.21, 3], gap='medium')
            with c1:
                st.write(''' 
                            Given the following program, what is the final value of C?
                            - A is equal to 167
                            - B is 91
                            - C is 0

                            ```python
                            While A-2 is strictly greater than B:
                                Subtract two from A
                                And add one to C
                            ```
                        ''')
                trig_key = f"see_answer_{level}_{topic}_5"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                if see_answer:
                    _, cleft, cright = st.columns([0.1, 2, 2], gap='medium')
                    with cleft:
                        st.write("**:green[SOLUTION]**")
                        st.write(r"""
                                    This program is equivalent to:
                                    - Initially, we have
                                    
                                    $\qquad \qquad A_0 = 167, \quad B = 91, \quad C_0 = 0$

                                    While the condition 
                                    
                                    $\qquad \quad A_n - 2 > B \;$ holds $\; \Leftrightarrow \; A_n > 93$

                                    we perform:
                                    
                                    $\qquad \qquad \qquad \begin{cases} A_{n+1} = A_n - 2 \\ C_{n+1} = C_n + 1 \end{cases}$
                                """)
                    with cright:
                        st.write(r"""
                                    - The loop stops when $A_n \le 93$.

                                    Hence, after exactly $\boxed{n = \tfrac{A_0 - B}{2} = 37}$ iterations, we obtain:

                                    $\qquad \qquad A = 93,\quad \boxed{\, C = n = 37 \,}$
                                """)
                        st.write("""
                                    **:blue[Python script]**
                                    ```python
                                    A, B, C = 167, 91, 0

                                    while A - 2 > B:
                                        A += -2
                                        C += 1

                                    print(C)
                                    ```
                                """)

        with st.expander("**:green[Câu 6]**"):
            c1, c2 = st.columns([1.21, 2.88], gap='large')
            with c1:
                st.write(
                    r'''
                        Given the following function definition:

                        ```python
                        define f(x):
                            result = 1
                            for i from 1 to x (inclusively):
                                result = result + i 
                        return result
                        ```

                        How many **additions** will take place while evaluating 
                        
                        $\qquad \qquad \qquad \qquad f(f(f(3)))$
                    '''
                )
                trig_key = f"see_answer_{level}_{topic}_6"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                if see_answer:
                    cleft, _, cright = st.columns([2.88, 0.1, 2.44], gap='medium')
                    with cleft:
                        st.write(r"""
                                    **:green[SOLUTION]**

                                    Từ định nghĩa `def f(x)`, ta thấy rằng $f$ thực hiện đúng :blue[$x$ phép cộng] với mọi giá trị đầu vào $x$, và

                                    $\qquad \qquad f(x) \; = \; 1 + \displaystyle \sum_{u=1}^x u \; = \; 1 + \dfrac{x(x+1)}{2}$

                                    do đó, số phép cộng trong $f(f(f(3)))$ bao gồm:
                                    - Bước 1. Trong $f(3)$ có $3$ phép cộng, hơn nữa $f(3) = 7$
                                    - Bước 2. Tương tự 
                                    
                                    $\qquad f(f(3)) = f(7)$ có $7$ phép cộng, và $f(f(3)) = 29$
                                """)
                    with cright:
                        st.write("""
                                    **:blue[Python script]**

                                    ```python
                                    def f(x):
                                        res = 1
                                        cnt_addition = 0
                                        
                                        for i in range(1, x+1):
                                            res += i
                                            cnt_addition += 1
                                        
                                        print(f"No of additions: {cnt_addition}")
                                        
                                        return res

                                    final_res = f(f(f(3)))
                                    ```    
                                """)
                    st.write(r"Như vậy, $f(f(f(3)))$ có tổng cộng $\boxed{3 + 7 + 29 = 39}$ (phép cộng)")

        with st.expander("**:green[Câu 7]**"):
            c1, c2 = st.columns([1.21, 2.88], gap='medium')
            with c1:
                st.write(r'''
                            Cho một :green[list] với $99$ số phân biệt (distinct integers) trong tập 
                            
                            $\qquad \qquad \qquad 1, 2, \ldots, 100$

                            Hãy viết một chương trình để tìm ra số bị thiếu
                        ''')
                trig_key = f"see_answer_{level}_{topic}_7"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                if see_answer:
                    cleft, cright = st.columns([3, 2], gap='medium')
                    with cleft:
                        st.write(r"""
                                    **:green[SOLUTION]**

                                    Có một mẹo cực nhanh cho bài toán này, thay vì loop qua từng số rồi dò xem nó có trong bộ hay không 
                                    (có độ phức tạp O(n x n = n^2)) ?

                                    Thay vào đó, ta chỉ cần đúng O(n) với

                                    - Bước 1. Tính tổng $S_n$ tất cả các số đã có trong bộ (với complexity O(n))
                                    - Bước 2. Tính tổng tất cả $100$ số từ $1$ đến $100$ qua công thức 

                                    $\qquad \qquad \qquad \qquad \dfrac{n (n+1)}{2} = 5050$

                                    Khi đó, số bị thiếu sẽ là $\boxed{\, 5050 - S_n \,}$ 
                                """)
                    with cright:
                        st.write("""
                                    **:blue[Python script]**
                                    ```python
                                    # the given set of 99 distinct integers
                                    nums = ... 

                                    # Sum of this set
                                    Sn = sum([x for x in num])

                                    # Missing number
                                    print(5050 - Sn)
                                    ```
                                """)

        with st.expander("**:green[Câu 8]**"):
            c1, c2 = st.columns([1.21, 4.11], gap='large')
            with c1:
                st.write(r'''
                            Give a fast way to multiply an integer by 7 without using the multiplication (*) operator?
                        ''')
                trig_key = f"see_answer_{level}_{topic}_8"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                if see_answer:
                    cleft, cright = st.columns([2, 3], gap='medium')
                    with cleft:
                        st.write(r"""
                                    **:green[SOLUTION]**

                                    - Using 
                                    ```python
                                    (x << 3) - x, 
                                    ```
                                    where `<<` is the **:red[bit-shift left operator]**. 
                                    - `x << 3` is equivalent to `x * (2^3)`.

                                    Hence `(x << 3) - x` is `x * 7`
                                """)
                    with cright:
                        st.write("""
                                    **:blue[Python script]**
                                    ```python
                                    x = 9

                                    # Nhân trực tiếp với 7
                                    print(x * 7)

                                    # Left-shift operator (Dịch trái 3 bit)
                                    ls3_x = x << 3

                                    print('Verification:', ls3_x - x == x*7)
                                    ```
                                """)

        with st.expander("**:green[Câu 9]**"):
            c1, c2 = st.columns([1.21, 4.11], gap='large')
            with c1:
                st.write(r'''
                            How do you swap two integers, $i$ and $j$, without using additional storage space?
                        ''')
                trig_key = f"see_answer_{level}_{topic}_9"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                if see_answer:
                    cleft, cright = st.columns([2, 3], gap='large')
                    with cleft:
                        st.write("**:green[SOLUTION]**")
                        st.write('''
                                    **:blue[Approach 1]**
                                    ```python
                                    # store the sum of i and j
                                    i = i + j
                                    
                                    # change j to i's value
                                    j = i - j
                                    
                                    # change i to j's value
                                    i = i - j
                                    ```
                                ''')
                    with cright:
                        st.write('''
                                    **:blue[Approach 2]**
                                    
                                    Using bitwise XOR, knowing that `x ^ x = 0` and `0 ^ x = x`

                                    ```python
                                    i = i ^ j
                                    
                                    # since j = i ^ (j ^ i) = i
                                    j = j ^ i

                                    # since i = (i ^ j) ^ i = j
                                    i = i ^ j
                                    ```
                                ''')

    elif level == 'Trung bình':
        with st.expander("**:green[Câu 1]**"):
            c1, c2 = st.columns([1.21, 2.88], gap='large')
            with c1:
                st.write("""
                            A company has 1000 sample products of identical appearance but different quality. 
                            
                            A scale F is a toolbox that can compare sample X to Y and return a boolean TRUE if X is better than Y and FALSE if otherwise.
                            
                            What is the minimum number of comparisons needed (apply scale between two samples), to ensure we `find the best and the worst` among those 1000 products
                        """, unsafe_allow_html=True)
                options = ["A. 2000", "B. 1998", "C. 1498", "D. 1001", "E. 2*log2(1000)"]
                columns = st.columns([2, 3, 2])
                for idx, res in enumerate(options):
                    col = columns[idx % 3]
                    with col:
                        st.write(res)
                _, c, _ = st.columns([1, 2, 1])
                with c:
                    trig_key = f"see_answer_{level}_{topic}_1"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                if see_answer:
                    cleft, cright = st.columns([3, 4], gap='medium')
                    with cleft:
                        st.write('**:green[SOLUTION]**')
                        st.write(r'''
                                    - Nếu làm kiểu “tìm max rồi tìm min” riêng biệt sẽ tốn

                                    $\qquad \qquad 2 \times 999 = 1998$ lần so sánh 
                                    
                                    do đó, pp này không tối ưu.
                                    - Tuy nhiên, ta sẽ tối ưu là chia để trị + tận dụng thông tin từ các trận thua/thắng.
                                ''')
                        img_path = Path(__file__).parent / "assets" / "DSA/medium" / f"pic_01.png"
                        if img_path.exists():
                            st.image(img_path)
                    with cright:
                        st.write(r"""
                                    Theo đó,
                                    
                                    $\; \diamond$ Bước 1: Ghép đôi và so sánh lần đầu (500 phép so sánh)
                                    - Ghép ngẫu nhiên 1000 sản phẩm thành **500 cặp**.
                                    - So sánh từng cặp, sẽ có thắng có thua;  
                                    - Tách thành 2 nhóm: :green[500 winners] và :red[500 losers]
                                    
                                    $\; \diamond$ Bước 2. Tìm sản phẩm tốt nhất (499 lần so sánh)
                                    - Sản phẩm tốt nhất chắc chắn nằm trong nhóm 500 người thắng (vì nếu nó thua bất kỳ ai thì không thể là tốt nhất).

                                    $\; \diamond$ Bước 3: Tìm sản phẩm tệ nhất (499 lần so sánh)
                                    - Sản phẩm tệ nhất chắc chắn nằm trong nhóm 500 người thua (vì nếu nó thắng bất kỳ ai thì không thể là tệ nhất).

                                    Như vậy, ta chỉ cần 
                                    
                                    $\qquad \qquad \boxed{500 \, + \, 499 \, + \, 499 \; = \; 1498}$ (comparisons)
                                """)

        with st.expander("**:green[Câu 2]**"):
            c1, c2 = st.columns([1.21, 4.11], gap='large')
            with c1:
                st.write(''' 
                            Find all datetime format YYYYMMDD from 1600s to 2500 such that the term YYYYMMDD is a perfect square.
                            For example

                                    dt = 2024-10-01  
                                    
                            holds since   
                            
                                20241001 = 4499 ^ 2
                        ''')
                _, c, _ = st.columns([1, 2, 1])
                with c:
                    st.write('')
                    trig_key = f"see_answer_{level}_{topic}_2"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
                    st.write('')
            with c2:
                if see_answer:
                    cleft, cright = st.columns([3.5, 2], gap='medium')
                    with cleft:
                        st.write("""
                                    **:green[SOLUTION]**

                                    Tùy thuộc vào ngôn ngữ lập trình và các thư viện tương ứng bạn sử dụng.

                                    Ở đây tôi sẽ dùng Python với 2 phương pháp tiếp cận

                                    - **Cách 1.** Dùng pandas để tạo các ngày trong khoảng thời gian cho trước
                                    ```python
                                    import pandas as pd

                                    # List of dates between 1600-01-01 and 2499-12-31
                                    dt_rgn = pd.date_range('1600-01-01', '2499-12-31')

                                    # Loop and find
                                    for dt in dt_rgn:
                                    
                                        # convert to integer type
                                        dt_int = int(dt.strftime('%Y%m%d'))
                                        dt_sqrt = int(dt_int**0.5)

                                        # condition
                                        if dt_sqrt**2 == dt_int:
                                            print(f"{dt} is a squared number, since {dt_int} = {dt_sqrt}^2")
                                    ```
                                """)
                    with cright:
                        st.write("""
                                    **Cách 2**
                                    ```python
                                    import datetime

                                    def is_valid_date(num):
                                        s = str(num)
                                        if len(s) != 8:
                                            return False
                                        year = int(s[:4])
                                        month = int(s[4:6])
                                        day = int(s[6:8])
                                        try:
                                            datetime.date(year, month, day)
                                            return True
                                        except:
                                            return False

                                    results = []
                                    for n in range(4000, 5000):
                                        sq = n * n
                                        if is_valid_date(sq):
                                            results.append((sq, n))
                                    ```
                                """)

        with st.expander("**:green[Câu 3]**"):
            c1, c2 = st.columns([1.21, 2.88], gap='medium')
            with c1:
                st.write(r'''
                            We define the function $f$ and the operator $\oplus$ as:
                            
                            $\qquad \qquad f(x, y) \; = \; x \oplus  y \; = \; \dfrac{xy}{x+y}$

                            Find conjunction $10$ times of $2$ with this function
                        ''')
                _, c, _ = st.columns([1, 2, 1])
                with c:
                    st.write('')
                    trig_key = f"see_answer_{level}_{topic}_3"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
                    st.write('')
            with c2:
                if see_answer:
                    cleft, cmid, cright = st.columns([4.5, 4, 5], gap='medium')
                    with cleft:
                        st.write(r"""
                                    **:green[SOLUTION]**

                                    - Dễ dàng thấy rằng 

                                    $\qquad \; \dfrac{1}{x \oplus y} \; = \; \dfrac{x+y}{xy} \; = \; \dfrac{1}{x} + \dfrac{1}{y}$

                                    - Đề bài yêu cầu tính

                                    $\qquad \qquad \quad \underbrace{2 \oplus 2 \oplus \dots \oplus 2}_{n \text{ lần}}$
                                """)
                    with cmid:
                        st.write('Từ các giả thiết, dẫn đến')
                        st.write(r"$\qquad \quad \dfrac{1}{\underbrace{2 \oplus 2 \oplus \dots \oplus 2}_{n \text{ lần}}} \; = \; \dfrac{n}{2}$")
                        st.write("Cuối cùng, thay $n=10$, ta được")
                        st.latex(r"\boxed{\underbrace{2 \oplus 2 \oplus \dots \oplus 2}_{n \text{ lần}} \; = \; 0.2}")
                    with cright:
                        st.write(r"""
                                    **:blue[Python script]**

                                    ```python
                                    def f(x, y):
                                        return (x * y) / (x + y)

                                    result = 2

                                    # conjunction 10 times (9 iterations)
                                    for _ in range(9):
                                        result = f(result, 2)
                                    
                                    print(result)
                                    ```
                                """)

        with st.expander("**:green[Câu 4]**"):
            c1, c2 = st.columns([1.21, 4.11], gap='large')
            with c1:
                st.write(r'''
                            Find the smallest subset of integers that you can use to produce 
                            
                            $\qquad \quad \qquad \big\lbrace 1, 2, \ldots, 40 \big \rbrace$ 

                            by only using $+$ or $-$

                            Each number in the subset can be used at most one time.
                        ''')
                _, c, _ = st.columns([1, 2, 1])
                with c:
                    st.write('')
                    trig_key = f"see_answer_{level}_{topic}_4"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
                    st.write('')
            with c2:
                if see_answer:
                    cleft, _, cright = st.columns([5, 0.1, 6], gap='medium')
                    with cleft:
                        st.write(r'''
                                    **:green[SOLUTION]**

                                    Để xây dựng tập con nhỏ nhất các số nguyên sao cho chỉ dùng phép $+$ và $-$, mỗi số trong tập được dùng tối đa một lần,
                                    mỗi "chữ số" chỉ nhận một trong ba giá trị: $\lbrace-1, 0, 1 \rbrace$; tương ứng với việc:
                                    - trừ số đó đi,
                                    - không dùng số đó
                                    - cộng số đó vào

                                    Vì vậy tập tối ưu chính là các lũy thừa của 3:
                                    
                                    $\qquad \qquad S \; = \; \big\lbrace 3^0,\, 3^1, \, 3^2, \, 3^3 \big\rbrace = \big \lbrace 1, \, 3, \, 9, \, 27 \big\rbrace$

                                    - **:blue[Tính đúng.]** Với $S$ đã cho; $\forall \, n \, \in \, [-40, 40]$ đều có thể biểu diễn duy nhất dưới dạng:

                                    $\qquad \qquad \quad n \; = \; e_0 \cdot 1 + e_1 \cdot 3 + e_2 \cdot 9 + e_3\cdot 27$

                                    trong đó $e_i \, \in \, \lbrace -1, 0, 1 \rbrace$.
                                ''')
                    with cright:
                        st.write(r"""
                                    Do đó

                                    $\qquad \quad \displaystyle \mathcal{A} = \Big\lbrace n \; = \; \sum_{k=0}^3 e_k \cdot 3^k \Big| \; e_i \, \in \, \lbrace -1, 0, 1 \rbrace \Big\rbrace \; = \; [-40, 40]$

                                    - **:blue[Tính tối thiểu (không thể dùng ít hơn 4 số)]**

                                    Số lượng tổ hợp dấu khác nhau tối đa là $3^k$ (mỗi số có $3$ lựa chọn: $+$, $-$, hoặc không dùng).
                                    Trong đó có cả số $0$ và các số âm, nên số lượng số dương khác nhau tối đa tạo được là

                                    $\qquad \qquad \qquad \qquad \qquad \qquad \dfrac{3^k - 1}{2}$  (số hạng)

                                    Như vậy, ta cần

                                    $\qquad \qquad \qquad \dfrac{3^k - 1}{2} \geq 40 \; \Rightarrow \; 3^k \geq 81 \;$ hay $\; k \geq 4$

                                    Vậy $4$ là số phần tử nhỏ nhất có thể và tập con nhỏ nhất cần tìm là

                                    $\qquad \qquad \qquad \qquad \qquad \color{Blue} \boxed{S \; = \; \big \lbrace 1, \, 3, \, 9, \, 27 \big\rbrace}$
                                """)

        with st.expander("**:green[Câu 5]**"):
            c1, c2 = st.columns([1.21, 4.11], gap='large')
            with c1:
                st.write('''
                            Develop an algorithm to find both the minimum and maximum of a list of $n$ numbers using no more than $3n/2$ comparisons.
                        ''')
                _, c, _ = st.columns([1, 2, 1])
                with c:
                    st.write('')
                    trig_key = f"see_answer_{level}_{topic}_5"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
                    st.write('')
            with c2:
                if see_answer:
                    st.write("**:green[SOLUTION]**")
                    cleft, _, cright, _ = st.columns([3, 0.1, 2, 0.1], gap='medium')
                    with cleft:
                        st.write(r"""
                                    For an unsorted array of $n$ numbers, it takes $n-1$ comparisons to identify
                                    either the minimum or the maximum of the array. 
                                    However, it takes at most $3n/2$ comparisons to identify both the minimum and the maximum. 
                                    If we separate the elements to $n/2$ pairs, compare the elements in each pair and put the 
                                    smaller one in group $A$ and the larger one in group $B$. 
                                """)
                    with cright:
                        st.write(r"""
                                    This step takes $n/2$ comparisons. 
                                    Since the minimum of the whole array must be in group $A$ and the maximum must be in group B, 
                                    we only need to find the minimum in A and the maximum in B, either of which takes $n/2 - 1$ comparisons. 
                                    So the total number of comparisons is at most $3n/2$
                                """)

    elif level == 'Khó':
        with st.expander("**:green[Câu 1 (Poisonous wine)]**"):
            c1, _, c2 = st.columns([1.21, 0.288, 4.1])
            with c1:
                st.write(""" 
                            You've got $1000$ bottles of wine for a birthday party. 
                            
                            $20$ hours before the party, the winery sent you an :red[urgent message] that one of the bottles 
                            was **:red[poisoned]**.

                            - You happen to have $10$ lab rats that you can use to test whether a bottle is poisoned or not.
                            - The poison is so strong that any amount will kill a mouse in **:orange[exactly $18$ hours]**. 
                            - But before the death on the $18$ th hour, there are no other symptoms.

                            Is there a sure way that you can find the poisoned bottle using the 10 mice before the party?
                        """)
                _, c, _ = st.columns([1, 2, 1])
                with c:
                    st.write('')
                    trig_key = f"see_answer_{level}_{topic}_1"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
                    st.write('')
            with c2:
                if see_answer:
                    st.write("**:green[SOLUTION]**")
                    cleft, _, cright, _ = st.columns([2.38, 0.2, 1.2, 0.121], gap='small')
                    with cleft:
                        st.write(r"""
                                    If the mice can be tested sequentially to eliminate half of the bottles each time,
                                    the problem becomes a simple binary search problem. 
                                    
                                    $10$ mice can identify the poisonous bottle in up to $1024$ bottles of wines. 
                                """)

                        img_path = Path(__file__).parent / "assets" / "DSA/hard" / f"pic_01.png"
                        if img_path.exists():
                            st.image(img_path)

                        st.write(r"""
                                    Unfortunately, since the symptom won't show up until $18$ hours later and we only have $20$ hours, 
                                    we cannot sequentially test the mice.

                                    Nevertheless, the binary search idea still applies. All integers between $1$ and $1000$ can be 
                                    expressed in $10$-bit binary format. 
                                    
                                    For example, bottle $1000$ can be labeled as **:red[11111]:blue[0]:red[1]:blue[000]** since 
                                    
                                    $\qquad \qquad \qquad \qquad 1000 = 2^9 + 2^8 + 2^7 + 2^6 + 2^5 + 2^3$
                                """)

                    with cright:
                        st.write(r"""
                                    Now 
                                    - let mouse $1$ take a sip from every bottle that has a $1$ in the **first bit** (the lowest bit
                                    on the right); 
                                    - let mouse $2$ take a sip from every bottle with a $1$ in the **second bit**; ... ;and,
                                    - finally, let mouse $10$ take a sip from every bottle with a 1 in the **$10$th bit** (the highest bit).
                                    
                                    Eighteen hours later, if we line up the mice from the highest to the lowest bit and treat a
                                    live mouse as 0 and a dead mouse as I, we can easily back track the label of the
                                    poisonous bottle. 
                                    
                                    For example, if the 6th, 7th, and 9th mice are dead and all others are
                                    alive, the line-up gives the sequence **:blue[0]:red[1]:blue[0]:red[11]:blue[00000]** and 
                                    the label for the poisonous bottle is 
                                    
                                    $\qquad \qquad 28 + 26 + 25 =352.$
                            """)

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

        with st.expander("**:green[Câu 5]**"):
            c1, c2 = st.columns([1, 2.5], gap='medium')
            with c1:
                st.write('Tìm $x$ biết')
                st.latex('\\sqrt{3} \\cos 5x \\, - \\, 2 \\sin 3x \\cos 2x - \\sin x \\; = \\; 0')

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

        with st.expander("**:green[Câu 4]**"):
            c1, c2 = st.columns([1.21, 2.44], gap='medium')
            with c1:
                st.write('Giải PT')
                st.latex('\\dfrac{(1 + \\sin x + \\cos 2x) \\cdot \\sin \\left( x + \\tfrac{\\pi}{4} \\right)}{1 + \\tan x} = \\dfrac{\\sqrt{2}}{2} \\cos x')
                trig_key = f"see_answer_{level}_{topic}_4"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    st.write('**:green[SOLUTION]**')
                    st.write('''
                                - ĐKXĐ:

                                $\\qquad \\quad \\begin{cases} \\quad \\cos x \\, \\neq \\, 0 \\\\ \\; 1 + \\tan x \\, \\neq \\, 0 \\end{cases}$
                                $\\; \\Rightarrow \\; \\boxed{x \\neq \\lbrace \\tfrac{\\pi}{2} + k \\pi, \\; -\\tfrac{\\pi}{4} + k \\pi \\rbrace }$
                            ''')
                    with c2:
                        st.write('- PT đã cho tương đương với')
                        st.write('$\\qquad \\begin{array}{rlll} & (1 + \\sin x + \\cos 2x) \\cdot \\dfrac{\\sqrt{2}}{2} (\\sin x + \\cos x) &=& \\dfrac{1}{\\sqrt{2}} \\cos x (1 + \\tan x) \\\\ \\\\ \\Rightarrow & \\quad (1 + \\sin x + \\cos 2x) \\; \\cdot \\; (\\sin x + \\cos x) & = & (\\cos x + \\sin x) \\\\ \\\\ \\Rightarrow & \\qquad (\\sin x + \\cos x) \\cdot (\\sin x + \\cos 2x) &=& \\qquad 0 \\end{array}$')
                        st.write('''
                                    do đó

                                    $\\qquad \\left[ \\begin{array}{lcl} \\sin x + \\cos x &=& 0 \\\\ \\\\ \\sin x + \\cos 2x &=& 0 \\end{array} \\right.$
                                    $\\; \\Rightarrow \\; \\left[ \\begin{array}{lcl} \\sin \\left( x + \\tfrac{\\pi}{4} \\right) &=& 0 \\qquad \\Rightarrow \\; x = -\\tfrac{\\pi}{4} + k \\pi
                                        \\\\ \\\\ 
                                        -2 \\sin^2 x + \\sin x + 1 &=& 0 \\qquad \\Rightarrow \\; \\boxed{x = \\left\\lbrace -\\tfrac{\\pi}{6} + k 2\\pi, \\tfrac{7\\pi}{6} + k2\\pi \\right\\rbrace } \\end{array} \\right. (k \\in \\mathbb{Z})$
                                ''')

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
            c1, c2 = st.columns([1, 2], gap='large')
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
                            - The policeman can start at any intersection, and he can only traverse streets, going from one intersection to another.

                            How many street segments are there in the shortest path that visits each street segment at least once? 
                        ''')
                trig_key = f"see_answer_{level}_{topic}_1"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                cleft, cright = st.columns([4, 5], gap='medium')
                if see_answer:
                    with cleft:
                        st.write(r'''
                                    **:green[SOLUTION]**

                                    We have $6$ **:green[odd-degree vertices]** 
                                    
                                    $\qquad \qquad \qquad \quad E, H, B, C, J, K$
                                    
                                    with $12$ intersections (look at the image on the right)

                                    Euller said: :blue["Only if all vertex are even degree, Eulerian path is possible, this is, 
                                    cross one side once."], and we have 6 odd-degree vertices

                                    To find an Euler path in this graph, we must **:blue[add two edges]** to connect two pairs of neighbour 
                                    odd-vertex so they become even-degree vertex.

                                    Therefore, the final answers is 
                                    
                                    $\qquad \qquad \qquad \quad \color{Blue} \boxed{17 + 2 = 19}$
                                ''')

                    with cright:
                        st.write("")
                        st.write("")
                        st.write("")
                        img_path = Path(__file__).parent / "assets" / "graph_theory/easy" / f"pic_01.png"
                        if img_path.exists():
                            st.image(img_path)

        with st.expander('**:green[Câu 2 (Handshaking lemma)]**'):
            c1, c2 = st.columns([1.21, 4.11], gap='medium')
            with c1:
                st.write('Prove that the sum of the degrees of the vertices of any finite graph is even')
                _, c, _ = st.columns([1, 2, 1])
                with c:
                    st.write('')
                    trig_key = f"see_answer_{level}_{topic}_2"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
                    st.write('')
            with c2:
                if see_answer:
                    cleft, _, cright, _ = st.columns([2.88, 0.2, 2.44, 0.1], gap='medium')
                    with cright:
                        st.write("""
                                    **:green[SOLUTION]**

                                    Mỗi cạnh nối đúng hai đỉnh (hoặc nối một đỉnh với chính nó nếu cho phép khuyên).

                                    - Khi thêm một cạnh thường: bậc của hai đỉnh tăng thêm 1 → tổng bậc tăng 2.
                                    - Khi thêm một khuyên: bậc của một đỉnh tăng thêm 2 → tổng bậc tăng 2.

                                    Ban đầu đồ thị không có cạnh thì tổng bậc = 0 (chẵn).  
                                    Mỗi lần thêm cạnh, tổng bậc tăng đúng 2 đơn vị, nên luôn giữ được tính chẵn.

                                    Vậy tổng bậc của mọi đồ thị hữu hạn luôn là số chẵn.
                                """)
                    with cleft:
                        st.write("")
                        img_path = Path(__file__).parent / "assets" / "graph_theory/easy" / f"pic_02.png"
                        if img_path.exists():
                            st.image(img_path)

        with st.expander('**:green[Câu 3 (Simple graph)]**'):
            c1, c2 = st.columns([1.21, 4.11], gap='large')
            with c1:
                st.write('Show that every simple graph has $2$ vertices of the same degree.')
                _, c, _ = st.columns([1, 4, 1])
                with c:
                    st.write('')
                    trig_key = f"see_answer_{level}_{topic}_3"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
                    st.write('')
            with c2:
                if see_answer:
                    cleft, _, cright, _ = st.columns([3, 0.2, 1, 0.2], gap='medium')
                    with cleft:
                        st.write(r"""
                                    **:green[SOLUTION]**
                                    
                                    Xét đồ thị đơn $G$ có $n$ đỉnh ($n \ge 2$).
                                    
                                    - Bậc của mỗi đỉnh chỉ có thể thuộc tập $\{0, 1, 2, \dots, n-1\}$.
                                    - Tuy nhiên, không thể đồng thời tồn tại một đỉnh bậc $0$ và một đỉnh bậc $n-1$, vì nếu có đỉnh nối 
                                    với tất cả $n-1$ đỉnh còn lại thì không còn đỉnh nào cô lập.
                                    
                                    Do đó, các bậc thực tế chỉ có thể nhận tối đa $n-1$ giá trị khác nhau.

                                    Vì có $n$ đỉnh mà chỉ có tối đa $n-1$ bậc khả dĩ, theo nguyên lý chuồng bồ câu, ít nhất 
                                    hai đỉnh phải cùng bậc.                                
                                """)
                    with cright:
                        img_path = Path(__file__).parent / "assets" / "graph_theory/easy" / f"pic_03.png"
                        if img_path.exists():
                            st.image(img_path)

        with st.expander('**:green[Câu 4 (complete graph)]**'):
            c1, c2 = st.columns([1.21, 4.11], gap='medium')
            with c1:
                st.write('Prove that a complete graph with n vertices contains $\\tfrac{n(n-1)}{2}$ edges.')
                _, c, _ = st.columns([1, 4, 1])
                with c:
                    st.write('')
                    trig_key = f"see_answer_{level}_{topic}_4"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
                    st.write('')
            with c2:
                if see_answer:
                    cleft, _, cright, _ = st.columns([1.6, 0.1, 2.2, 0.1], gap='medium')
                    with cleft:
                        st.write(r"""
                                    **:green[SOLUTION]**
                                    
                                    Chứng minh bằng quy nạp theo $n$:
                                    - Khi $n = 1$, đồ thị đầy đủ $G_1$ không có cạnh nào.
                                    
                                    $\qquad \qquad \qquad \qquad \qquad \dfrac{1\cdot(1-1)}{2} = 0$
                                    
                                    đúng.
                                    - Giả sử $G_k$ có đúng $\dfrac{k(k-1)}{2}$ cạnh.
                                """)
                    with cright:
                        st.write(r"""
                                    - Bước quy nạp: Xét $G_{k+1}$. Lấy $G_k$ và thêm một đỉnh mới. Khi đó, đỉnh mới phải nối với tất cả $k$
                                    đỉnh cũ → cần thêm đúng $k$ cạnh. Tổng số cạnh của $K_{k+1}$ là:
                                    
                                    $\qquad \qquad \quad \quad \begin{array}{rcl} \dfrac{k(k-1)}{2} + k &=& \dfrac{k(k-1) + 2k}{2} \\[9pt] &=& \dfrac{k^2 - k + 2k}{2} \\[9pt] &=& \dfrac{k^2 + k}{2} \; = \; \dfrac{(k+1) \cdot ((k+1)-1)}{2} \end{array}$ 

                                    Theo nguyên lý quy nạp, mệnh đề đúng với mọi $n \geq 1$.
                                """)

        with st.expander('**:green[Câu 5 (Graph distance satisfies the triangle inequality)]**'):
            c1, c2 = st.columns([1.21, 4.11], gap='large')
            with c1:
                st.write(r'''
                            If the distance $d(u,v)$ between two vertices $u$ and $v$ that can be connected by a path in a graph 
                            is defined to be the length of the shortest path connecting them.
                            
                            Prove that the :blue[distance function] satisfies the triangle inequality: 
                            
                            $\qquad \quad d(u,v) + d(v,w) \geq d(u,w)$.
                        ''')
                _, c, _ = st.columns([1, 2, 1])
                with c:
                    st.write('')
                    trig_key = f"see_answer_{level}_{topic}_5"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
                    st.write('')
            with c2:
               if see_answer:
                    cleft, _, cright, _ = st.columns([2.44, 0.1, 2.88, 0.2], gap='medium')
                    with cleft:
                        st.write(r"""
                                    **:green[SOLUTION]**

                                    Giả sử $u, v, w$ là các đỉnh có thể nối với nhau bằng đường đi.
                                    - Gọi $P$ là đường đi ngắn nhất từ $u$ đến $v$ (độ dài $d(u,v)$) và 
                                    - $Q$ là đường đi ngắn nhất từ $v$ đến $w$ (độ dài $d(v,w)$).

                                    Ghép $P$ với $Q$ ta được một đường đi từ $u$ đến $w$ có độ dài

                                    $\qquad \qquad \qquad \qquad d(u,v) + d(v,w).$ 

                                    Vì $d(u,w)$ là độ dài của đường đi ngắn nhất từ $u$ đến $w$, nên

                                    $\qquad \qquad \qquad d(u,w) \le d(u,v) + d(v,w).$
                                """)
                    with cright:
                        st.write("")
                        st.write("")
                        img_path = Path(__file__).parent / "assets" / "graph_theory/easy" / f"pic_05.png"
                        if img_path.exists():
                            st.image(img_path)

        with st.expander('**:green[Câu 6 (bipartite)]**'):
            c1, c2 = st.columns([1.21, 3.69], gap='large')
            with c1: 
                st.write('Show that if every component of a graph is bipartite, then the graph is bipartite')
                _, c, _ = st.columns([1, 2, 1])
                with c:
                    trig_key = f"see_answer_{level}_{topic}_6"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
                    st.write('')
            with c2:
               if see_answer:
                    with c1:
                        img_path = Path(__file__).parent / "assets" / "graph_theory/easy" / f"pic_06.png"
                        if img_path.exists():
                            st.image(img_path)

                    st.write("**:green[SOLUTION]**")
                    cleft, _, cright, _ = st.columns([2.38, 0.2, 2.88, 0.2])
                    with cleft:
                        st.write(r"""
                                    Giả sử $G$ có các thành phần liên thông $G_1, G_2, \dots, G_k$.
                                    
                                    Theo giả thiết, mỗi $G_i$ đều là bipartite, nên tồn tại cách phân hoạch tập đỉnh của $G_i$ thành 
                                    $2$ tập độc lập $A_i$ và $B_i$ (không có cạnh nào nằm trong $A_i$ hay trong $B_i$).
                                    
                                    Đặt:

                                    $\qquad \qquad \displaystyle A = \bigcup_{i=1}^k A_i, \qquad B = \bigcup_{i=1}^k B_i.$
                                """)
                    with cright:
                        st.write(r"""
                                    Ta khẳng định rằng $(A, B)$ là một phân hoạch bipartite của $G$:

                                    1. $A \cup B = V(G)$ và $A \cap B = \emptyset$ (vì các thành phần liên thông rời nhau).

                                    2. Không có cạnh nào nằm hoàn toàn trong $A$ hoặc hoàn toàn trong $B$. 
                                    Thật vậy, mọi cạnh của $G$ đều nằm trong đúng một thành phần liên thông $G_i$. 
                                    Trong $G_i$, cạnh đó phải nối một đỉnh thuộc $A_i$ với một đỉnh thuộc $B_i$. 
                                    Do đó, cạnh đó nối một đỉnh thuộc $A$ với một đỉnh thuộc $B$.

                                    Vậy $G$ là bipartite.
                                """)

        with st.expander('**:green[Câu 7 (Unique path in a tree)]**'):
            c1, c2 = st.columns([1.21, 4.11], gap='medium')
            with c1: 
                st.write('If $u$ and $v$ are two vertices of a tree, show that there is a unique path connecting them')

        with st.expander('**:green[Câu 8 (Bipartite tree)]**'):
            c1, c2 = st.columns([1.21, 4.11], gap='medium')
            with c1: 
                st.write('Showthat any tree with at least two vertices is bipartite')

    elif level == 'Trung bình':
        with st.expander('**:green[Câu 1 (finite graph)]**'):
            c1, c2 = st.columns([1.21, 4.11], gap='medium')
            with c1: 
                st.write('Prove that a finite graph is bipartite if and only if it contains no cycles of odd length.')

        with st.expander('**:green[Câu 2 (Odd-degree vertex)]**'):
            c1, c2 = st.columns([1.21, 4.11], gap='medium')
            with c1: 
                st.write('''
                            Prove that if $u$ is a vertex of odd degree in a graph, then there exists 
                            a path from $u$ to another vertex $v$ of the graph where $v$ also has odd degree.
                        ''')

        with st.expander('**:green[Câu 3 (Eulerian path)]**'):
            c1, c2 = st.columns([1.21, 4.11], gap='medium')
            with c1: 
                st.write('''
                            - i) Show that any graph where the degree of every vertex is even has an Eulerian cycle. 
                            - ii) Show that if there are exactly two vertices a and b of odd degree, there is an Eulerian path from $a$ to $b$. 
                            - iii) Showthat if there are more than two vertices of odddegree, it is impossible to construct an Eulerian path.
                        ''')

        with st.expander('**:green[Câu 4 (Hamiltonian circuit)]**'):
            c1, c2 = st.columns([1.21, 4.11], gap='medium')
            with c1: 
                st.write('''
                            An $n$-cube is a cube in $n$ dimensions. 
                            - A cube in one dimension is a line segment; 
                            - in $2$ dimensions, it’s a square, 
                            - in $3$ dimensions, a normalcube, 
                            
                            and in general,to go to the nextdimension, a copy of the cube is made and all corresponding vertices are connected. 
                            
                            If we consider, the cube to be composed of the vertices and edges only, show that every $n$-cube has a **:blue[Hamiltonian circuit]**
                        ''')

        with st.expander('**:green[Câu 5]**'):
            c1, c2 = st.columns([1.21, 4.11], gap='medium')
            with c1: 
                st.write('Prove that a tree on $n$ vertices has exactly $n-1$ edges.')

elif topic == 'Poly, Exp & Loga Eq':
    if level == 'Dễ':
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns([1, 3.5], gap='medium')
            with c1:
                st.write('Giải PT')
                st.write('$\\qquad \\qquad \\log_{\\left( \\log_5 x \\right)} 5 \\; = \\; 2$')
                trig_key = f"see_answer_{level}_{topic}_1"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    with c2:
                        cleft, cmid, cright = st.columns([2, 2, 3], gap='small')
                        with cleft:
                            st.write('**:green[SOLUTION]**')
                            st.write('Đặt $\\color{Blue} t = \\log_5 x$, khi đó PT trở thành')
                            st.write('$\\qquad \\qquad \\qquad \\log_t 5 = 2$')
                            st.write('trong đó $\\begin{cases} t \\geq 0 \\\\ t \\neq 1 \\end{cases}$')
                        with cmid:
                            st.write('Tiếp theo, ta có')
                            st.write('$\\qquad \\qquad \\qquad t^2 = 5$')
                            st.write('Kết hợp với điều kiện của $t$, ta được')
                            st.write('$\\qquad \\qquad \\qquad t = \\sqrt{5}$')
                        with cright:
                            st.write('Do đó')
                            st.write('$\\qquad \\qquad \\log_5 x = \\sqrt{5}$')
                            st.write('hay')
                            st.write('$\\qquad \\qquad \\qquad \\color{Blue} \\boxed{ x = 5^{\\sqrt{5}} }$')

        with st.expander('**:green[Câu 2]**'):
            c1, c2 = st.columns([1.1, 2.5], gap='medium')
            with c1:
                st.write('Giải PT')
                st.write('$\\qquad (\\sqrt{10} + 1)^{\\log_3 x} - (\\sqrt{10} - 1)^{\\log_3 x} = 5x$')
                trig_key = f"see_answer_{level}_{topic}_2"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    st.write('**:green[SOLUTION]**')
                    st.write('$\\quad \\diamond$ Điều kiện $\\color{Blue} \\boxed{x > 0}$,')
                    st.write('$\\quad \\diamond$ Đầu tiên, ta thấy rằng:')
                    st.write('$\\qquad \\; \\color{Green} \\boxed{ (\\sqrt{10} + 1) = \\dfrac{3}{(\\sqrt{10} - 1)} = \\left( \\dfrac{(\\sqrt{10} - 1)}{3} \\right)^{-1}}$')
                    with c2:
                        cleft, cright = st.columns([2.44, 2.88], gap='medium')
                        with cleft:
                            st.write('Đặt')
                            st.write('$\\qquad \\qquad t = \\log_3 x \\; \\Rightarrow \\; x = 3^t$')
                            st.write('Khi đó, PT trở thành')
                            st.write('$\\qquad (\\sqrt{10} + 1)^{t} - (\\sqrt{10} - 1)^{t} = 5 \\cdot \\left( 3^{t} \\right)$')
                            st.write('Chia 2 vế cho $3^t$,')
                            st.write('$\\qquad \\qquad \\left( \\dfrac{\\sqrt{10} + 1}{3} \\right)^{t} - \\left( \\dfrac{\\sqrt{10} - 1}{3} \\right)^{t} = 5$')
                            st.write('Đặt tiếp $u = \\left( \\dfrac{\\sqrt{10} + 1}{3} \\right)^{t} \\, \\Rightarrow \\begin{cases} t = \\log_{[(\\sqrt{10}+1)/3]} u \\\\ \\\\ \\left( \\tfrac{\\sqrt{10} - 1}{3} \\right)^{t} = \\dfrac{1}{u} \\end{cases}$')
                        with cright:
                            st.write('với điều kiện $\\color{Red} \\boxed{u > 0}$, và PT đã cho trở thành')
                            st.write('$\\qquad \\quad \\boxed{u - \\dfrac{1}{u} = 3} \\; \\Rightarrow \\; u^2 - u - 5 = 0 \\; \\Rightarrow \\color{Red} \\boxed{u = \\dfrac{5 + \\sqrt{29}}{2}}$')
                            st.write('lấy logarithm theo $\\tfrac{\\sqrt{10} + 1}{3}$')
                            st.write('$\\qquad \\qquad \\qquad \\quad t = \\log_{[(\\sqrt{10} + 1)/3]} \\left( \\dfrac{5 + \\sqrt{29}}{2} \\right)$')
                            st.write('Cuối cùng, thay $x = 3^t$ ta được')
                            st.write('$\\qquad \\qquad \\qquad \\quad \\color{Blue} \\boxed{x = \\left( \\dfrac{5 + \\sqrt{29}}{2} \\right)^{\\log_{[(\\sqrt{10} + 1)/3]} 3} }$')

        with st.expander('**:green[Câu 3]**'):
            c1, c2 = st.columns([1, 2.44], gap='medium')
            with c1:
                st.write('Rút gọn')
                st.write('$\\qquad \\quad \\sqrt{1 + 2\\sqrt{1 + 3\\sqrt{1 + 4\\sqrt{1 + \\ldots}}}}$')
                trig_key = f"see_answer_{level}_{topic}_3"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    st.write('**:green[SOLUTION]**')
                    st.write('Bài toán này còn được biết đến với tên gọi **:blue[Ramanujan nested radical]**')
                    with c2:
                        cleft, cright = st.columns([1.2, 2], gap='medium')
                        with cleft:
                            st.write('Biểu thức trên có một quy luật trong chuỗi lồng các phép cộng với $1$, nó đến từ đẳng thức')
                            st.write('$\\qquad \\quad n^2 = 1 + (n-1)(n+1)$')
                            st.write('theo đó')
                            st.write('$\\qquad \\qquad \\begin{cases} 3 \\, = \\, \\sqrt{1 + 2 \\cdot 4} \\\\ 4 \\, = \\, \\sqrt{1 + 3 \\cdot 5} \\\\ 5 \\, = \\, \\sqrt{1 + 4 \\cdot 6} \\\\ \\ldots \\end{cases}$')
                            st.write('Tóm lại, ta được')
                        with cright:
                            st.latex('''
                                        \\begin{array}{rclcc}
                                            3 &=& \\sqrt{1 + 2 \\cdot 4} \\\\
                                              &=& \\sqrt{1 + 2 \\sqrt{1 + 3 \\cdot 5} } \\\\
                                              &=& \\sqrt{1 + 2 \\sqrt{1 + 3 \\sqrt{1 + 4 \\cdot 6}} } \\\\
                                              &=& \\sqrt{1 + 2 \\sqrt{1 + 3 \\sqrt{1 + 4 \\sqrt{1 + 5 \\cdot 7} }} }
                                              &=& \\ldots
                                        \\end{array}
                                    ''')
                            st.write('Do đó,')
                            st.write('$\\qquad \\qquad \\qquad \\qquad \\color{Blue} \\boxed{\\sqrt{1 + 2\\sqrt{1 + 3\\sqrt{1 + 4\\sqrt{1 + \\ldots}}}} = 3}$')

        with st.expander('**:green[Câu 4]**'):
            c1, c2 = st.columns([1.21, 4.11], gap='large')
            with c1:
                st.write('Cho $a, b \\in \\mathbb{R}$ thỏa')
                st.write(r"$\qquad \qquad \qquad \dfrac{a}{b} \, + \, \dfrac{b}{a} \; = \; 2,$")
                st.write("Tính")
                st.write(r'$\qquad \qquad \left( \dfrac{a}{b} \right)^{2027} \; + \; \left( \dfrac{b}{a} \right)^{2027}$')
                _, c, _ = st.columns([1.21, 2, 1])
                with c:
                    trig_key = f"see_answer_{level}_{topic}_4"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                if see_answer:
                    st.write("**:green[SOLUTION]**")
                    cleft, cright = st.columns([2.5, 3.5], gap='medium')
                    with cleft:
                        st.write(r"Với mọi $a, b \neq 0$; ta đặt")
                        st.write(r"$\qquad \qquad \qquad \qquad x \, = \, \dfrac{a}{b}$")
                        st.write('Khi đó, đẳng thức đã cho trở thành')
                        st.write(r"$\qquad \qquad \qquad x \, + \, \dfrac{1}{x} \; = \; 2, \quad x > 0$")
                    with cright:
                        st.write('suy ra')
                        st.write(r"$\qquad \qquad \qquad \qquad x^2 - 2x + 1 \; = \; 0 \quad \Rightarrow \quad \boxed{x = 1}$")
                        st.write('Như vậy,')
                        st.write(r"$\qquad \qquad \boxed{\, \left( \dfrac{a}{b} \right)^{2027} \; + \; \left( \dfrac{b}{a} \right)^{2027} \; = \; x^{2027} \, + \, \dfrac{1}{x^{2027}} \; = \; 2 \; }$")

        with st.expander('**:green[Câu 5]**'):
            c1, c2 = st.columns([1, 3], gap='medium')
            with c1:
                st.write('Cho $\\alpha, \\beta, \\gamma$ là các nghiệm của phương trình')
                st.write('$\\qquad \\qquad x^3 - 3x + 9 = 0$')
                st.write('Hãy xác định chính xác giá trị của biểu thức')
                st.write('$\\qquad \\quad \\dfrac{\\alpha^2}{\\beta \\cdot \\gamma} + \\dfrac{\\beta^2}{\\alpha \\cdot \\gamma} + \\dfrac{\\gamma^2}{\\beta \\cdot \\alpha}$')
                _, c, _ = st.columns([1,2.38,1])
                with c:
                    st.write("")
                    trig_key = f"see_answer_{level}_{topic}_5"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
                    st.write("")
            with c2:
                if see_answer:
                    cleft, cright = st.columns([2, 3.5])
                    with cleft:
                        st.write("**:green[SOLUTION]**")
                        st.write('Từ các giả thiết, ta được')
                        st.write(r'$\quad (x - \alpha) (x - \beta) (x - \gamma) \; = \; x^3 \, - \, 3x \, + \, 9$')
                        st.write('tức là')
                        st.write(r"$\qquad \quad \begin{cases} \; \alpha \, + \, \beta \, + \, \gamma \; = \; 0 \\[6pt] \, \alpha \beta  + \alpha \gamma + \beta \gamma \; = \; 3 \\[6pt] \quad - \, \alpha \, \beta \, \gamma \qquad = \quad 9 \end{cases}$")
                        st.write('bằng phương pháp đồng nhất hệ số đa thức.')
                    with cright:
                        st.write("Hơn nữa, ta có")
                        st.write(r"$\quad \begin{array}{rcl} \alpha^3 \, + \, \beta^3 \, + \, \gamma^3 \, - 3\alpha \beta \gamma &=& (\alpha + \beta)^3 +\gamma^3 - 3 \alpha \beta (\alpha + \beta + \gamma) \\[5pt] &=& (\alpha + \beta + \gamma) \cdot \left[ \left( (\alpha + \beta)^2 + (\alpha +\beta) \gamma + \gamma^2 \right) \, - \, 3 \alpha \beta \right] \\[5pt] &=& (\alpha + \beta + \gamma)\cdot \left( \alpha^2 + \beta^2 + \gamma^2 - \alpha \beta -\alpha \gamma-\beta\gamma \right) \end{array}$")
                        st.write(r'Thay $\alpha + \beta + \gamma = 0$ vào vế phải đẳng thức ở trên, dẫn đến')
                        st.write(r'$\qquad \qquad \quad \alpha^3 \, + \, \beta^3 \, + \, \gamma^3 \, - 3\alpha \beta \gamma \; = \; 0 \quad \Rightarrow \quad \alpha^3 \, + \, \beta^3 \, + \, \gamma^3 \; = \; 3\alpha \beta \gamma$')
                        st.write('Do đó,')
                        st.write(r"$\qquad \qquad \qquad \qquad \boxed{\; \dfrac{\alpha^2}{\beta \cdot \gamma} + \dfrac{\beta^2}{\alpha \cdot \gamma} + \dfrac{\gamma^2}{\beta \cdot \alpha} \; = \; \dfrac{\alpha^3 + \beta^3+\gamma^3}{\alpha \beta \gamma} \; = \; 3 \,}$")

        with st.expander('**:green[Câu 6]**'):
            c1, c2 = st.columns([1.1, 4.11], gap='large')
            with c1:
                st.write('Giải PT')
                st.write('$\\qquad x \\; = \\; \\sqrt{x + \\sqrt{x + \\sqrt{x + \\ldots }}}$')
                _, c, _ = st.columns([1,2,1])
                with c:
                    trig_key = f"see_answer_{level}_{topic}_6"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                if see_answer:
                    cleft, _, cright, _ = st.columns([2, 0.2, 3, 0.1])
                    with cleft:
                        st.write("**:green[SOLUTION]**")
                        st.write(r"- Đầu tiên, điều kiện xác định là $x \geq 0$.")
                        st.write("- Tiếp theo, bình phương $2$ vế, ta được")
                        st.write(r"$\qquad \quad x^2 \; = \; x \, + \, \underset{x}{\underbrace{\sqrt{x+\sqrt{x +\sqrt{x + \ldots}}}}} \; = \; 2x$")
                        st.write("hay")
                        st.write(r"$\qquad \qquad \qquad \quad x^2 \, - \, 2x \; = \; 0$")
                        st.write(r"Do đó, tập nghiệm của PT này là $\boxed{\, \lbrace 0, \, 2 \rbrace \,}$")
                        st.write('Ở mức độ cơ bản, ta có thể dừng ở bước tìm nghiệm trên. Nếu muốn trình bày thật chặt chẽ ở mức nâng cao, cần xét tính hội tụ hoặc định nghĩa biểu thức qua giới hạn của các căn hữu hạn: :blue[*một dãy (số dương) đơn điệu tăng và bị chặn trên thì hội tụ*]')
                    with cright:
                        st.write('Đặt')
                        st.write(r"$\qquad \qquad \qquad u_1=\sqrt{x}, \quad u_{n+1}=\sqrt{x+u_n},\quad x\geq 0.$")
                        st.write("1. Chứng minh dãy bị chặn trên bởi $x + 1$, tức là")
                        st.write(r'$\qquad \qquad \qquad \qquad 0 \leq u_n \leq x+1, \quad \forall n$')
                        st.write(r'Bằng quy nạp, dễ thấy rằng $u_1 \leq x+1$; nên giả sử giả thiết đúng đến $n=k$, tức là $u_k \leq x+1$, ta sẽ chứng minh $u_{k+1} \leq x+1$. Thật vậy,')
                        st.write(r'$\qquad \qquad u_{k+1}^2 \; = \; u_k + x \; \leq (x+1) + x \; \leq \; (x+1)^2, \quad \forall x \geq 0$')
                        st.write(r"2. Chứng minh dãy đơn điệu, đặt $f(u) = \sqrt{x + u}, \quad x \geq 0$. Khi đó $f$ là hàm đơn điệu tăng với mọi $u \geq 0$. Do đó, nếu")
                        st.write(r"$\qquad \qquad \qquad \begin{array}{rcl} u_n \; \leq \; u_{n+1} \quad \Rightarrow \; \qquad f(u_n) & \leq & f(u_{n+1}) \\[6pt] \Rightarrow \quad \sqrt{x + u_n} & \leq & \sqrt{x+ u_{n+1}} \\[6pt] u_{n+1} & \leq & u_{n+2} \end{array}$")
                        st.write(r'Vì $u_2 \geq u_1$ nên dẫn đến $u_{n+1} \geq u_n, \quad \forall n \quad \Rightarrow \quad (u_n)_n$ là dãy đơn điệu tăng')

    elif level == 'Trung bình':
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns([1, 3.2], gap='medium')
            with c1:
                st.write('Giải PT')
                st.write('$\\qquad 3 \\, = \\, \\sqrt[3]{x + \\sqrt[3]{x + \\sqrt[3]{x + \\ldots} } }$')
                _, c, _ = st.columns([1,2,1])
                with c:
                    trig_key = f"see_answer_{level}_{topic}_1"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                if see_answer:
                    cleft, _, cright = st.columns([2.2, 0.2, 3])
                    with cleft:
                        st.write("**:green[SOLUTION]**")
                        st.write('Ta có')
                        st.write(r'$\qquad \qquad \begin{array}{rcl} & 3 &=& \sqrt[3]{x + \underset{3}{\underbrace{\sqrt[3]{x + \sqrt[3]{x + \sqrt[3]{x + \ldots}}}}}} \\[19pt] \Rightarrow & 3 & = & \; \sqrt[3]{x \quad + \quad 3} \\[9pt] \Rightarrow & 27 & = & \quad x \; + \; 3 \\[9pt] \Rightarrow & x & = & \quad \quad 24 \end{array}$')
                        st.write('Để phần lập luận trở nên chặt chẽ hơn, đặt')
                        st.write(r"$\qquad \qquad \qquad u_1=\sqrt[3]{x}, \quad u_{n+1}=\sqrt[3]{x+u_n}, \quad x > 0$")
                        st.write('ta sẽ chứng minh $(u_n)_n$ là dãy đơn điệu tăng và bị chặn trên')
                    with cright:
                        st.write(r"""
                                    1. Chứng minh $(u_n)$ bị chặn trên bởi $x + 1$, bằng quy nạp, ta thấy rằng:
                                    - Khi $n=1$, dễ thấy rằng $u_1 = \sqrt[3]{x} \leq x + 1, \quad \forall x \geq 0$
                                    - Giả sử khẳng định đúng đến $n=k$, tức là $u_k \leq x+1$
                                    - Khi $n=k+1$, 

                                    $\qquad \qquad \qquad u_{k+1}^3 \, = \, x + u_k \; \leq \; 2x + 1 \; \leq \; (x+1)^3$

                                    2. Chứng minh tính đơn điệu, đặt $f(u) = \sqrt[3]{x + u}$ với $x \geq 0$. Ta có:
                                    - $f$ là hàm số đơn điệu tăng nên $f(u) \geq f(v), \quad \forall u > v$ 
                                    - $u_2 = \sqrt[3]{x + \sqrt[3]{x}} \geq \sqrt[3]{x} = u_1$
                                    - Nếu $u_{n+1} \geq u_n$ thì $u_{n+2} = f(u_{n+1}) \geq f(u_n) = u_{n+1}$                                    

                                    Do đó 
                                    
                                    $\qquad \qquad \qquad \qquad \qquad u_{n+1} \geq u_n \quad \forall n$ 
                                    
                                    nên $(u_n)$ là dãy đơn điệu tăng.
                                """)

        with st.expander('**:green[Câu 2]**'):
            c1, c2 = st.columns([1.21, 4.11], gap='large')
            with c1:
                st.write("""
                            Find a polynomial of degree $3$ with leading coefficient $1$ and roots equal 
                            to the squares of roots of the polynomial:
                         """, unsafe_allow_html=True) 
                st.latex(r"z^3 - 5z + 2") 
                _, c, _ = st.columns([1.1, 2, 1])
                with c:
                    trig_key = f"see_answer_{level}_{topic}_2"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                if see_answer:
                    cleft, _, cright, _ = st.columns([3, 0.1, 2.8, 0.1])
                    with cleft:
                        st.write(r"""
                                    **:green[SOLUTION]**

                                    Let $z_1, z_2, z_3$ be the roots of the given polynomial.
                                    
                                    Since the leading coefficient of the new polynomial is $1$, we write
                                """)
                        st.write(r"$\qquad \qquad \qquad g(z) \; = \; z^3+Az^2+Bz+C$")
                        st.write(r"- The roots of $g(z)$ are $z_1^2, z_2^2, z_3^2$.")
                        st.write("By Vieta's formulas:")
                        st.write(r"$\qquad \qquad \quad \left\{\begin{array}{lcl} A &=& -(z_1^2+z_2^2+z_3^2) \\[8pt] B &=& z_1^2z_2^2+z_2^2z_3^2+z_1^2z_3^2 \\[8pt] C &=& -z_1^2z_2^2z_3^2 \end{array}\right.$")
                        st.write("- Applying Vieta's formulas to the original polynomial, we obtain:")
                        st.write(r"$\qquad \qquad \qquad \begin{cases} z_1+z_2+z_3=0 \\[3pt] z_1z_2+z_2z_3+z_1z_3=-5 \\[3pt] z_1z_2z_3=-2 \end{cases}$")

                    with cright:
                        st.write("**Calculating the coefficients:**")
                        st.write("- For convenience, let:")
                        st.write(r"$\qquad \qquad \qquad \begin{aligned} S_1&=-(z_1+z_2+z_3)=0 \\[3pt] S_2&=z_1z_2+z_2z_3+z_1z_3=-5 \\[3pt] S_3&=-(z_1z_2z_3)=2 \end{aligned}$")
                        st.write("- Using the algebraic identities, we get:")
                        st.write(r"$\qquad \quad \begin{cases} z_1^2+z_2^2+z_3^2 = S_1^2-2S_2=10 \\[8pt] B=S_2^2-2S_1S_3=25\\[8pt] z_1^2z_2^2z_3^2 = S_3^2=4 \end{cases} \quad \Rightarrow \;\; \begin{cases} A =-10 \\[8pt] B = 25 \\[8pt] C = -4 \end{cases}$")
                        st.write(r"""
                                    Hence, the required polynomial is 
                                    
                                    $\qquad \qquad \qquad \quad \quad g(z)=z^3-10z^2+25z-4$, 
                                    
                                    and the sum of all coefficients is $1+A+B+C=\boxed{12}$
                                """)

        with st.expander('**:green[Câu 3]**'):
            c1, c2 = st.columns([1, 3], gap='medium')
            with c1:
                st.write("""Tìm $f(x)$ biết rằng:""", unsafe_allow_html=True) 
                st.latex(r"2f(x) + f(1 - x) = x^2") 
                _, c, _ = st.columns([1.21, 1.74, 1])
                with c:
                    trig_key = f"see_answer_{level}_{topic}_3"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                if see_answer:
                    cleft, _, cright = st.columns([2, 0.3, 3.2])
                    with cleft:
                        st.write("**:green[SOLUTION]**")
                        st.write('Đặt $x = 1-t$, ta có:')
                        st.write(r'$\qquad \qquad \quad 2 f(1 - t) + f(t) \; = \; (1-t)^2$')
                        st.write('Vì vai trò của $x, t$ tương đương với nhau khi biểu diễn, ta được hệ sau')
                        st.write(r"$\qquad \qquad \begin{cases} 2f(x) + f(1-x) \; = \; x^2 \\[3pt] \; f(x) \; + 2f(1-x) \; = \; (x-1)^2 \end{cases}$")
                    with cright:
                        st.write(r'Giờ hãy xem $u=f(x)$ và $v=f(1-x)$, khi đó ta giải hệ PT hai ẩn')
                        st.write(r"$\qquad \qquad \quad \quad \begin{cases} 2u + v \; = \; x^2 \\[3pt] \; u \; + 2v \; = \; (x-1)^2 \end{cases} \quad \Rightarrow \quad \begin{cases} u \; = \; \dfrac{2x^2 - (1-x)^2}{3} \\[9pt] v \; = \; \dfrac{2(x-1)^2-x^2}{3} \end{cases}$")
                        st.write('Do đó')
                        st.write(r"$\qquad \qquad \qquad \qquad \qquad \quad \boxed{\; f(x) \; = \; \dfrac{2x^2 - (1-x)^2}{3} }$")

    elif level == 'Khó':    
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns([1.21, 4.11], gap='large')
            with c1:
                st.write('Giải hệ PT')
                st.write('$\\qquad \\begin{cases} (x + y)^2 - \\dfrac{5}{x^2} + 1 = 0 \\\\ \\\\ x(x + y + 1) - 3 \\; = \\, 0 \\end{cases}$')
                _, c, _ = st.columns([1, 2, 1])
                with c:
                    trig_key = f"see_answer_{level}_{topic}_1"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                if see_answer:
                    st.write("**:green[SOLUTION]**")
                    cleft, _, cright = st.columns([2, 0.1, 5])
                    with cleft:
                        st.write(r"Điều kiện xác định: $\boxed{x \neq 0}$")
                        st.write(r'Khi đó, hệ PT đã cho tương đương với')
                        st.write(r"$\qquad \quad \begin{cases} (x+y)^2 - \dfrac{5}{x^2} + 1 = 0 \\[6pt] (x+y+1) \; - \; \dfrac{3}{x} \; = \, 0 \end{cases}$")
                        st.write('Để đơn giản hơn, ta đặt')
                        st.write(r"$\qquad \qquad \quad \begin{cases} u = x+y \\[3pt] v = 1/x \end{cases}$")
                    with cright:
                        st.write('Khi đó, hệ PT đã cho trở thành')
                        st.write(r"$\qquad \quad \begin{cases} u^2 - 5v^2 + 1 = 0 \\[6pt] u \; - \; 3v +1 \; = \, 0 \end{cases} \; \; \Rightarrow \; \; \begin{cases} u \; = \; 3v - 1 \\[6pt] (3v-1)^2 - 5v^2 + 1 = 0  \end{cases} \; \; \Rightarrow \; \; \begin{cases} u \; = \; 3v - 1 \\[6pt] 4v^2 -6v + 2 = 0  \end{cases}$")
                        st.write('Từ đây, ta được:')
                        st.write(r'- Nếu $v = 1 \; \Rightarrow \; u = 2 \; \Longrightarrow \; \; (x, y) \, = \, (1, 1)$')
                        st.write(r'- Nếu $v = \dfrac{1}{2} \; \Rightarrow \; u = \dfrac{1}{2} \; \Longrightarrow \; \; (x, y) \, = \, \left(2, \dfrac{-3}{2} \right)$')
                        st.write(r'Do đó, hệ PT đã cho có tập nghiệm $(x, y) = \Big\lbrace (1, 1), \; \left(2, \dfrac{-3}{2} \right) \Big\rbrace$')

        with st.expander('**:green[Câu 2]**'):
            c1, c2 = st.columns([1, 4.11], gap='medium')
            with c1:
                st.write('Giải hệ PT')
                st.write('$\\qquad \\begin{cases} xy \\, + \\, x \\, + \\, 1 \\; = \\; 7y \\\\ \\\\ x^2y + xy^2 + 1 = 13y^2 \\end{cases}$')
                _, c, _ = st.columns([1, 2, 1])
                with c:
                    trig_key = f"see_answer_{level}_{topic}_2"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                if see_answer:
                    cleft, _, cright = st.columns([2.88, 0.3, 5])
                    with cleft:
                        st.write("**:green[SOLUTION]**")
                        st.write(r"- Dễ dàng thấy rằng nếu $y = 0$ thì hệ PT vô nghiệm")
                        st.write(r"- Do đó, với mọi $y \neq 0$, chia $2$ vế của PT thứ nhất và PT thứ hai lần lượt cho $y$ và $y^2$, ta được")
                        st.write(r"$\qquad \qquad \qquad \begin{cases} \; x + \dfrac{x}{y} + \dfrac{1}{y} \; = \, 7 \\[12pt] \, x^2 + \dfrac{x}{y} + \dfrac{1}{y^2} = \, 13 \end{cases}$")
                        st.write('Đặt')
                        st.write(r"$\qquad \quad \begin{cases} u = x + \dfrac{1}{y} \\[6pt] v = \dfrac{x}{y} \end{cases} \quad \Rightarrow \quad \boxed{x^2+\dfrac{1}{y^2} =u^2-2v}$")
                    with cright:
                        st.write('Hệ PT đã cho trở thành')
                        st.write(r"$\qquad \qquad \begin{cases} \; u + v \; = 7 \\[3pt] \, u^2 - v = 13 \end{cases} \;\; \Rightarrow \;\; \begin{cases} \; v \; = 7 - u \\[3pt] \, u^2 + u - 20 = 0 \end{cases} \;\; \Rightarrow \;\; \left[ \begin{array}{rcl} (u, v) &=& (4, 3) \\[6pt] (u, v) &=& (-5, 12) \end{array}\right.$")
                        st.write('- TH1. Nếu $(u, v) = (4, 3)$, khi đó')
                        st.write(r'$\qquad \qquad \begin{cases} \, x + \dfrac{1}{y} = 4 \\[6pt] \, \dfrac{x}{y} \; = \; 3 \end{cases} \;\; \Rightarrow \;\; \begin{cases} \; x \, = \, 3y \\[3pt] \, x^2 -4x+3=0 \end{cases} \;\; \Rightarrow \;\; \left[ \begin{array}{rcl} (x,y) &=& \left( 1, \dfrac{1}{3} \right) \\[5pt] (x,y) &=& (3, 1) \end{array} \right.$')
                        st.write('- TH2. Nếu $(u, v) = (-5, 12)$, khi đó')
                        st.write(r'$\qquad \qquad \begin{cases} \, x + \dfrac{1}{y} = -5 \\[6pt] \, \dfrac{x}{y} \; = \; 12 \end{cases} \;\; \Rightarrow \;\; \begin{cases} \; x \, = \, 12y \\[3pt] \, x^2 -5x+12=0 \;\; \Longrightarrow \; \; x = \emptyset \end{cases}$')
                        st.write(r'Như vậy, tập nghiệm của hệ PT trên là $\boxed{\, \Big\lbrace (3,1), \; \left( 1, \dfrac{1}{3} \right) \Big\rbrace \,}$')

        with st.expander('**:green[Câu 3]**'):
            c1, c2 = st.columns([1, 3], gap='medium')
            with c1:
                st.write('Giải hệ PT')
                st.write('$\\quad \\begin{cases} (4x^2 + 1)x + (y-3) \\sqrt{5 - 2y} = 0 \\\\ \\\\ \\qquad 4x^2 \\, + \\, y^2 \\, + \\, 2 \\sqrt{3 - 4x} \\; = \\; 7 \\end{cases}$')
                _, c, _ = st.columns([1, 2, 1])
                with c:
                    trig_key = f"see_answer_{level}_{topic}_3"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                if see_answer:
                    cleft, _, cright = st.columns([2.38, 0.1, 2.88])
                    with cleft:
                        st.write("**:green[SOLUTION]**")
                        st.write(r"- ĐKXĐ: $\, \boxed{\, x \leq \dfrac{3}{4}, \;\; y \leq \dfrac{5}{2} \,}$")
                        st.write("- PT thứ nhất trong hệ tương đương với")
                        st.write(r"$\qquad \quad 2x\,(4x^2 + 1) \; = \; [ (5-2y) \, + \, 1 ] \sqrt{5-2y} \qquad (1)$")
                        st.write(r"$\quad$ Đặt")
                        st.write(r"$\qquad \qquad \qquad \qquad f(t) \; = \; t\left( 1 + t^2 \right)$")
                        st.write(r"$\quad$ khi đó, $(1)$ trở thành")
                        st.write(r"$\qquad \qquad \qquad \quad \; f(2x) \; = \; f(\sqrt{5-2y})$")
                        st.write(r"$\quad$ Mà:")
                        st.write(r"$\qquad \qquad \qquad f'(t) = 3t^2 + 1 \; > \; 0 \quad \forall t \in \mathbb{R}$")
                        st.write(r"$\quad$ Do đó, $f$ đồng biến (nghiêm ngặt) trên $\mathbb{R}$, dẫn đến:")
                        st.write(r"$\qquad \qquad \quad f(u) \, = \, f(v)$ khi và chỉ khi $u = v$")
                        st.write(r"$\quad$ suy ra")
                        st.write(r"$\qquad \quad f(2x) \; = \; f(\sqrt{5-2y}) \quad \Rightarrow \quad \begin{cases} \, 2x = \sqrt{5-2y} \\[3pt] \; x \geq 0 \end{cases}$")
                    with cright:
                        st.write(r"- Thay $y = \tfrac{5}{2} - 2x^2$ vào PT thứ hai trong hệ, ta được")
                        st.write(r"$\qquad \;\; \qquad 4x^2 \, + \, \left( \dfrac{5}{2} \, - \, 2x^2 \right)^2 \, + \, 2\sqrt{3 - 4x} \, - \, 7 \; = \; 0$")
                        st.write(r"$\quad$ Đặt")
                        st.write(r"$\qquad \qquad g(x) \; = \; 4x^2 \, + \, \left( \dfrac{5}{2} \, - \, 2x^2 \right)^2 \, + \, 2\sqrt{3 - 4x} \, - \, 7$")
                        st.write(r"$\quad$ Ta thấy rằng:")
                        st.write(r"$\qquad \diamond \; g$ có tập xác định là $\left( -\infty, \dfrac{3}{4} \right)$")
                        st.write(r"$\qquad \diamond \; g'(x) = \; 4 \cdot \left[ x\left( 4x^2 - 3 \right) -\dfrac{1}{\sqrt{3-4x}} \right] \; < \; 0, \quad \forall x \in \left( 0, \dfrac{3}{4} \right)$")
                        st.write(r'$\qquad \diamond \; g(0) \; \neq \; 0$ và $g\left( \dfrac{3}{4} \right)  \; \neq \; 0$')
                        st.write(r"$\quad$ Do đó, $g$ nghịch biến trên $\left( 0, \dfrac{3}{4} \right)$")
                        st.write(r"$\quad$ Mà $g\left( \dfrac{1}{2} \right) = 0$ nên $g(x) = 0$ có nghiệm duy nhất tại $x = \dfrac{1}{2}$")
                        st.write(r"- Do đó, hệ PT có nghiệm duy nhất tại $\boxed{(x, y) \; = \; \left( \dfrac{1}{2}, \, 2 \right)}$")

elif topic == "Giới hạn":
    if level == 'Dễ':
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns([1, 3])
            with c1:
                st.write('Tính $\\displaystyle \\lim_{n \\to \\infty} \\left( \\sqrt{n^2 + n + 1} - n \\right)$')
                trig_key = f"see_answer_{level}_{topic}_1"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))

                if see_answer:
                    st.write("**:green[SOLUTION]**")
                    st.write('Để tính giới hạn này, ta sẽ nhân liên hợp nó')
                    with c2:
                        st.write('với $\\left( \\sqrt{n^2 + n + 1} + n \\right)$, ta được')
                        st.latex(''' 
                                    \\displaystyle \\lim_{n \\to \\infty} \\left( \\sqrt{n^2 + n + 1} - n \\right) \\;
                                    = \\; \\lim_{n \\to \\infty} \\dfrac{\\left( n^2 + n + 1 \\right) - n^2}{\\sqrt{n^2 + n + 1} + n} \\;
                                    = \\; \\lim_{n \\to \\infty} \\dfrac{1 + \\tfrac{1}{n}}{\\sqrt{1 + \\tfrac{1}{n} + \\tfrac{1}{n^2}} + 1} \\;
                                    = \\; \\boxed{\\dfrac{1}{2} }
                                ''')

        with st.expander('**:green[Câu 2]**'):
            st.write('Với bất kỳ số nguyên $k > 2$, hỏi chuỗi nào trong các chuỗi sau đây sẽ triệt tiêu về $0$ khi $x \\to \\infty$')
            col_ans = st.columns(4)
            options = ["$a_k = ((2k + 1) / (2k + 2))^x$", "$b_k = (2k - 1)^x$", "$c_k = (2k + 1)^x$", "$d_k = ((2k - 1) / (2k - 2))^x$"]
            for idx, option in enumerate(col_ans):
                col = col_ans[idx]
                with col:
                    st.write(options[idx])

            trig_key = f"see_answer_{level}_{topic}_2"
            see_answer = st.button("Xem lời giải", key=hash(trig_key))
            if see_answer:
                cleft, cright = st.columns([1, 3], gap='medium')
                with cleft:
                    st.write('**:green[SOLUTION]**')
                    st.write('''
                                Các đáp án trên đều có một quy luật là số mũ theo $x$ nên nó chỉ triệt tiêu về $0$ nếu 
                                phần cơ số (base) bé hơn $1$. 
                                
                                Trong $4$ đáp án đã cho, ta thấy rằng:
                            ''')
                with cright:
                    st.write(''' 
                                - Với mọi $k > 2$ thì $\\begin{cases} 2k - 1 > 1 \\\\ 2k+1 > 1 \\\\ \\dfrac{2k-1}{2k-2} > 1  \\end{cases}$ 
                                nên các hệ số trong $3$ đáp án cuối đều lớn hơn $1$, nên chúng đều sẽ tiến về $+ \\infty$ khi
                                $x \\to +\\infty$
                                - Chỉ có $\\boxed{\\dfrac{2k+1}{2k+2} < 1}$ nên đáp án sẽ là $\\color{Blue} \\boxed{\\left( \\dfrac{2k+1}{2k+2} \\right)^x}$
                            ''')

        with st.expander('**:green[Câu 3]**'):
            c1, c2 = st.columns([1, 4], gap='medium')
            with c1:
                st.write('Tính $\\displaystyle \\lim_{n \\to \\infty} \\left( \\sum_{k=1}^n \\dfrac{k}{n^2} \\right)$')
                trig_key = f"see_answer_{level}_{topic}_3"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    with c2:
                        cleft, cright = st.columns([2, 3], gap='medium')
                        with cleft:
                            st.write("**:green[SOLUTION]**")
                            st.write('$\\forall n \\in \\mathbb{N}$, ta có')
                            st.write('$\\qquad \\displaystyle \\sum_{k=1}^n \\dfrac{k}{n^2} \\, = \\, \\dfrac{1}{n^2} \\cdot \\sum_{k=1}^n k \\, = \\, \\dfrac{\\tfrac{1}{2} n(n+1)}{n^2} = \\dfrac{n+1}{2n}$')
                        with cright:
                            st.write('Suy ra')
                            st.write('$\\qquad \\qquad \\qquad \\qquad \\boxed{\\displaystyle \\lim_{n \\to \\infty} \\left( \\sum_{k=1}^n \\dfrac{k}{n^2} \\right) = \\dfrac{1}{2} }$')

    elif level == "Trung bình":
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns([1, 4])
            with c1:
                st.write('Tính $\\displaystyle \\lim_{n \\to \\infty} \\left( \\dfrac{n-3}{n+3} \\right)^n$')
                trig_key = f"see_answer_{level}_{topic}_1"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    with c2:
                        cleft, cright = st.columns([2, 3.5], gap='medium')
                        with cleft:
                            st.write("**:green[SOLUTION]**")
                            st.write('Nhắc lại rằng')
                            st.write('$\\qquad \\qquad \\qquad \\displaystyle \\lim_{x \\to \\infty} \\left( 1 + \\dfrac{a}{x} \\right)^x \\, = \\, e^{a}$')
                        with cright:
                            st.write('Như vậy,')
                            st.write('$\\qquad \\qquad \\qquad \\qquad \\displaystyle \\lim_{n \\to \\infty} \\left( \\dfrac{n-3}{n+3} \\right)^n \\, = \\, \\lim_{n \\to \\infty} \\left( 1 - \\dfrac{6}{n+3} \\right)^n \\, = \\, e^{-6}$')

        with st.expander("**:green[Câu 2 (L'Hopital rule)]**"):
            c1, c2 = st.columns([1.2, 4], gap='large')
            with c1:
                st.write('Tính:')
                st.write('$\\qquad \\quad \\displaystyle L = \\lim_{x \\to 0} \\dfrac{\\exp({x^2}) - \\cos x}{x^2}$')
                trig_key = f"see_answer_{level}_{topic}_2"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    st.write('**:green[SOLUTION]**')
                    st.write(r"""
                                Nhắc lại **:blue[quy tắc L'Hopital (L'Hopital rule)]** khi tính giới hạn của :orange[dạng vô định] từ tỷ số
                                của $2$ hàm số $f(x), g(x)$ như $\dfrac{0}{0}$ hoặc $\dfrac{\infty}{\infty}$
                            """)
                    with c2:
                        cleft, cright = st.columns([1.7, 3.2], gap='medium')
                        with cleft:
                            st.write(r'''
                                        Theo đó, nếu $f, g$ là các hàm số thỏa mãn các điều kiện sau:
                                        - $f, g$ là các hàm liên tục và khả vi
                                        - $f(a) = g(a) = 0$ hoặc $f(a) = g(a) = \infty$
                                        - $g'(x) \neq 0$
                                        - $\lim_{x \to a} \dfrac{f'(x)}{g'(x)}$ tồn tại

                                        thì

                                        $\qquad \qquad \qquad \displaystyle \boxed{\lim_{x \to a} \dfrac{f(x)}{g(x)} = \lim_{x \to a} \dfrac{f'(x)}{g'(x)} }$
                                    ''')
                        with cright:
                            st.write(r'''
                                        Trong bài toán này, ta đặt:
                                        - $f(x) = \exp({x^2}) - \cos x \; \Rightarrow \; f'(x) = 2x e^{x^2} + \sin x \; \Rightarrow \; f^{''}(x) = 2(2x^2 + 1)e^{x^2} + \cos x$ 
                                        - $g(x) = x^2 \quad \Longrightarrow \quad g'(x) = 2x \quad \Longrightarrow \quad g^{''}(x) = 2$

                                        Lúc này

                                        $\qquad \qquad \qquad \qquad f'(0) = g'(0) = 0 \quad$ nhưng $\quad f''(0)=3, \; g''(0) = 2$

                                        do đó,

                                        $\qquad \qquad \qquad \qquad \qquad \color{Blue} \displaystyle \boxed{L = \lim_{x \to 0} \dfrac{f'(x)}{g'(x)} = \lim_{x \to a} \dfrac{f''(x)}{g''(x)} = \dfrac{3}{2}}$
                                    ''')

        with st.expander('**:green[Câu 3]**'):
            c1, c2 = st.columns([1, 4.6], gap='large')
            with c1:
                st.write('Tính:')
                st.write('$\\qquad \\qquad \\displaystyle \\lim_{x \\to 0} \\left( x^2 \\, \\sin \\dfrac{1}{x^2} \\right)$')
                st.write("mà không cần dùng đến L'Hopital. ")
                trig_key = f"see_answer_{level}_{topic}_3"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))

                if see_answer:
                    with c2:
                        cleft, cright = st.columns([3, 2], gap='medium')
                        with cleft:
                            st.write('**:green[SOLUTION]**')
                            st.write(r'''
                                        **:blue[Định lý giới hạn kẹp]** (hay còn được biết đến với tên :blue[Squeeze Theorem / Sandwich property]). 
                                        
                                        Cho các hàm số liên tục $f, g, h$ xác định trên miền $I$; giả sử tồn tại $L$ sao cho:
                                        
                                        $\qquad \qquad \quad g(x) \leq f(x) \leq h(x)$ 
                                        
                                        và 
                                        
                                        $\qquad \qquad \quad \displaystyle \lim_{x \to a} h(x) = \lim_{x \to a} g(x) = L$ 

                                        thì

                                        $\qquad \qquad \qquad \qquad \qquad \qquad \displaystyle \lim_{x \to a} f(x) = L$
                                    ''')
                        with cright:
                            st.write('Ta có')
                            st.write(r'$\qquad \qquad \quad -1 \; \leq \; \sin \left( \tfrac{1}{x^2} \right) \; \leq \; 1$')
                            st.write('dẫn đến')
                            st.write(r'$\qquad \qquad -x^2 \; \leq \; x^2 \sin \left( \tfrac{1}{x^2} \right) \; \leq \; x^2$')
                            st.write('Mà')
                            st.write(r'$\qquad \qquad \qquad \displaystyle \lim_{x \to 0} (-x^2) = \lim_{x \to 0} x^2 = 0$') 
                            st.write('Vậy')
                            st.write(r'$\qquad \qquad \qquad \displaystyle \boxed{\lim_{x \to 0} \left( x^2 \, \sin \dfrac{1}{x^2} \right) = 0}$')

        with st.expander('**:green[Câu 4]**'):
            c1, c2 = st.columns([1, 4.11], gap='large')
            with c1:
                st.write('Tính')
                st.write('$\\qquad \\qquad \\displaystyle \\lim_{x \\to 0} \\dfrac{\\sin x - \\tan x}{x^3}$')
                trig_key = f"see_answer_{level}_{topic}_4"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    with c2:
                        cleft, cmid, cright = st.columns([1.8, 3.9, 3.2], gap='medium')
                        with cleft:
                            st.write(r"""
                                        **:green[SOLUTION]**

                                        Đặt:
                                        - $f(x) = \sin x - \tan x$
                                        - $g(x) = x^3$
                                    """)
                        with cmid:
                            st.write(r"""
                                        Khi đó
                                        - $f'(0) = g'(0) = 0$
                                        - $f''(0) = g''(0) = 0$
                                        - $f'''(x) = \dfrac{-4 \sin^2 x - \cos^5 x - 2}{\cos^4 x} \quad$ và $\quad g'''(x) = 6$
                                    """)
                        with cright:
                            st.write('')
                            st.write("Áp dụng quy tắc L'Hopital, ta được")
                            st.write(r"$\qquad \displaystyle \boxed{\lim_{x \to 0} \dfrac{\sin x - \tan x}{x^3} = \lim_{x \to 0} \dfrac{f'''(0)}{g'''(0)} = \dfrac{-1}{2} }$")

        with st.expander('**:green[Câu 5]**'):
            c1, c2 = st.columns([0.9, 4.11], gap='medium')
            with c1:
                st.write('Tính:')
                st.write('$\\qquad \\quad \\displaystyle \\lim_{n \\to \\infty} \\left( \\sum_{k=1}^n \\dfrac{1}{k(k+1)} \\right)$')
                trig_key = f"see_answer_{level}_{topic}_5"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    with c2:
                        cleft, cmid, cright = st.columns([0.8, 2, 0.7], gap='medium')
                        with cleft:
                            st.write('**:green[SOLUTION]**')
                            st.write(r'Đặt $\displaystyle  S_n \; = \; \sum_{k=1}^n \; a_k$, trong đó:')
                            st.write(r'$\qquad a_k \; = \; \dfrac{1}{k(k+1)}$')
                            st.write('Khi đó, $S_n$ là chuỗi hội tụ nên giới hạn (của tổng chuỗi) này tồn tại.')
                        with cmid:
                            st.write('')
                            st.write('Hơn nữa, ta thấy rằng')
                            st.write(r'$\qquad \qquad \qquad \qquad \qquad a_k \; = \; \dfrac{1}{k} - \dfrac{1}{k+1} \quad \forall k \geq 1, \; k \in \mathbb{N}$')
                            st.write('suy ra,')
                            st.write(r'$\qquad \displaystyle \sum_{k=1}^n \dfrac{1}{k(k+1)} \, = \, \left( 1 - \dfrac{1}{2} \right) + \left( \dfrac{1}{2} - \dfrac{1}{3} \right) + \cdots + \left( \dfrac{1}{n} - \dfrac{1}{n+1} \right) \; = \; \dfrac{n}{n+1}$')
                        with cright:
                            st.write('')
                            st.write('')
                            st.write('Do đó:')
                            st.write(r'$\qquad \color{Blue} \displaystyle \boxed{ \lim_{n \to \infty} S_n \; = \; 1 }$')

    elif level == 'Khó':
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns([1, 4.5], gap='large')
            with c1:
                st.write('Tính')
                st.write('$\\qquad \\displaystyle \\lim_{n \\to \\infty} \\left( \\sum_{k=1}^n \\dfrac{k^2}{n^3} \\right)$')
                trig_key = f"see_answer_{level}_{topic}_1"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    with c2:
                        cleft, cright = st.columns([6, 5.6], gap='medium')
                        with cleft:
                            st.write('**:green[SOLUTION]**')
                            st.write('Ta thấy rằng $n^3$ bên trong tổng chuỗi hoàn toàn độc lập với $k$, do đó:')
                            st.write(r'$\qquad \qquad \qquad \displaystyle \sum_{k=1}^n \dfrac{k^2}{n^3} = n^{-3} \cdot \left( \sum_{k=1}^n k^2 \right) \; = \; \dfrac{n (n+1) (2n + 1)}{6n^3}$')
                            st.write('bởi đẳng thức sau (dễ dàng chứng minh được bằng phương pháp quy nạp)')
                            st.write(r'$\qquad \qquad \qquad \qquad \quad \displaystyle \sum_{k=1}^n \, k^2 \; = \; \dfrac{n(n+1)(2n+1)}{6}$')
                        with cright:
                            st.write('')
                            st.write('Mà')
                            st.write(r'$\qquad \displaystyle \lim_{n \to \infty} \dfrac{n (n+1) (2n + 1)}{6n^3} \, = \, \dfrac{1}{6} \cdot \lim_{n \to \infty} \left( 1 + \dfrac{1}{n} \right) \cdot \left( 2 + \dfrac{1}{n} \right) \, = \, \dfrac{1}{3}$')
                            st.write('Do đó')
                            st.latex(r'\displaystyle \boxed{\lim_{n \to \infty} \sum_{k=1}^n \dfrac{k^2}{n^3} \; = \; \dfrac{1}{3}}')

        with st.expander('**:green[Câu 2]**'):
            c1, c2 = st.columns([1, 5], gap='large')
            with c1:
                st.write('Tính')
                st.write('$\\qquad \\displaystyle \\lim_{n \\to \\infty} \\left( \\sum_{k=1}^n \\dfrac{k^3}{n^4} \\right)$')
                trig_key = f"see_answer_{level}_{topic}_2"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    with c2:
                        st.write('**:green[SOLUTION]**')
                        cleft, cright = st.columns([6, 5.6], gap='medium')
                        with cleft:
                            st.write(r'''
                                        Bằng lập luận tương tự như câu 1 phía trên, tuy nhiên ở đây ta có một thay đổi nhỏ trong đắng thức:

                                        $\qquad \qquad \qquad \qquad \quad \displaystyle \sum_{k=1}^n \, k^3 \; = \; \dfrac{n^2(n+1)^2}{4}$
                                    ''')
                        with cright:
                            st.write('Do đó (cũng với các thủ thuật tương tự), ta được:')
                            st.latex(r'\displaystyle \boxed{\lim_{n \to \infty} \sum_{k=1}^n \dfrac{k^3}{n^4} \; = \; \dfrac{1}{4}}')

    elif level == 'Cực khó':
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns([1.8, 5], gap='medium')
            with c1:
                st.write("Below is a list of asymptotic complexities of eight functions, each with input of length N:")
                c11, c12 = st.columns(2, gap='small')
                with c11:
                    st.write('''
                                - A. O(N^3)
                                - C. O(Sqrt(N))
                                - E. O(2^N)
                                - G. O(N!)
                            ''')
                with c12:
                    st.write('''
                                - B. O(Log(N))
                                - D. O(N * log(N))
                                - F. O(N^N)
                                - H. O(Log(Log(N)))
                            ''') 
                st.write("""
                            Sort the functions by order of growth, with slower-growing functions first. 
                            
                            Your solution should be a sequence of letters corresponding to the functions above. 
                            
                            For example, `BACFDEHG`.
                        """)
                trig_key = f"see_answer_{level}_{topic}_1"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    with c2:
                        cleft, cright = st.columns([2.44, 3.2], gap='medium')
                        with cleft:
                            st.write('**:green[SOLUTION]**')
                            st.write("- Đầu tiên, ta có nhóm hội tụ cực nhanh (mũ và lũy thừa)")
                            st.latex(r"n^n \; \gg \; n! \; \gg \; 2^n \; \gg \; n^3")
                            st.write("- Kế đến (nhóm hội tụ xung quanh bậc tuyến tính),") 
                            st.latex(r"n^3 \; \gg \; n*\log(n) \; \gg \; \sqrt{n}")
                            st.write("- Cuối cùng (nhóm hội tụ chậm dưới bậc căn thức),") 
                            st.latex(r"\sqrt{n} \; \gg \; \log(n) \; \gg \; \log(\log n)")
                            st.success("Do đó, thứ tự sắp xếp đúng (tăng dần) sẽ là **HBCDAEGF**")
                        with cright:
                            st.write(r'''
                                        Thật vậy, 
                                        - Vì $n > k, \; \forall k = \overline{1, n}$ nên do đó tích của chúng 
                                        
                                        $\qquad \qquad \displaystyle \left( \prod_{k=1}^n \, n \right) \; > \; \left( \prod_{k=1}^n \, k \right) \Rightarrow \boxed{n^n \; \gg \; n!}$
                                        
                                        - Ngoài ra, dễ dàng thấy được 
                                        
                                        $\qquad \quad \boxed{n! \; > \; 2^n, \quad n \geq 4} \;$ và $\; \boxed{2^n \; > \; n^3, \quad \forall n \geq 10}$
                                        - Hơn nữa, vì $n > \sqrt{n}$ và $n > \log n$ với mọi $n > 0$ nên hiển nhiên
                                        
                                        $\qquad \qquad \qquad \boxed{n^3 \; \gg \; n \cdot \log n} \;$ và $\; \boxed{n*\log(n) \; \gg \; \sqrt{n}}$
                                        - Cuối cùng, dùng L'Hoptial ta thấy 

                                        $\qquad \qquad \displaystyle \lim_{n \to \infty} \dfrac{\sqrt{n}}{\log n} \; = \; \lim_{n \to \infty} \dfrac{1 / (2\cdot\sqrt{n})}{1 / n} = \infty \quad \Rightarrow \quad \boxed{\sqrt{n} \; \gg \; \log n}$

                                        và bằng tính đơn điệu của hàm $\log$

                                        $\qquad \qquad \qquad \displaystyle x \, > \, \log x, \quad \forall x \quad \Rightarrow \quad \boxed{\log(n) \; \gg \; \log(\log n)}$
                                    ''')

elif topic == "XSTK":
    if level == "Dễ":
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns([1, 3.5], gap='medium')
            with c1:
                st.write('''
                            The three distinct entries of a **:blue[2 x 2 symmetric matrix]** are drawn from the **:blue[uniform distribution]** $[-60, 60]$. 

                            What is the **:blue[expected determinant]** of the matrix?
                        ''')
                trig_key = f"see_answer_{level}_{topic}_1"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))

                if see_answer:
                    with c2:
                        cleft, cright = st.columns([3, 5], gap='medium')
                        with cleft:
                            st.write("**:green[SOLUTION]**")
                            st.write(" Without lossing of generality, let")
                            st.write("$\\qquad \\qquad \\qquad \\qquad \\left[ \\begin{array}{ccl} X_{1} & X_2 \\\\ X_2 & X_3 \\end{array} \\right]$")
                            st.write("where $X_1, X_2, X_3 \\sim U = \\mathcal{U}([-60, 60])$, and hence")
                            st.write("$\\qquad \\qquad \\qquad \\det A = X_1 X_3 - X_2^2$")
                        with cright:
                            st.write("By independent assumptions and using the properties of uniformly distribution, we obtain:")
                            st.write("$\\qquad \\qquad \\qquad \\quad \\mathbb{E} ( \\det A ) = \\mathbb{E} X_1 \\cdot \\mathbb{E} X_3 - \\mathbb{E} X_2^2 = (\\mathbb{E} U)^2 - ( \\mathbb{E} \\, U^2 ) = 0 - 1200$")
                            st.write("since")
                            st.write("$\\qquad \\qquad \\qquad \\mathbb{E} \\, [U] \\, = \\, \\dfrac{a + b}{2}, \\quad$ and $\\quad \\mathbb{E} \\, [U^2] = \\dfrac{a^2 + ab + b^2}{3} \\qquad \\forall U \\sim \\mathcal{U} ([a, b])$")
                            st.success(r"Hence, the `Expected determinant` of $A$ is $-1200$")

        with st.expander('**:green[Câu 2]**'):
            c1, c2 = st.columns([1, 3.33], gap='medium')
            with c1:
                st.write('''
                            Two points are chosen, uniformly and independently distributed, on a line of length $60$. 
                            
                            What is **:blue[average (expected) distance]** between them?
                        ''')
                trig_key = f"see_answer_{level}_{topic}_2"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    with c2:
                        st.write('**:green[SOLUTION]**')
                        cleft, cright = st.columns([3.5, 5], gap='medium')
                        with cleft:
                            st.write(r"Let $X$, $Y$ are `rvs` which stand for 2 `random points` on the line length 60, then")
                            st.write("$\\qquad \\qquad \\qquad \\quad X, Y \\sim \\mathcal{U}([0, 60])$")
                            st.write(r" We need to find")
                            st.write("$\\qquad \\qquad \\quad \\displaystyle \\mathbb{E}[ | X - Y | ] = \\iint_{\\Omega} |x - y| \\cdot f_{X, Y} dx dy$")
                            st.write("where")
                            st.write("$\\qquad \\qquad \\begin{array}{ccl} \\Omega &=& \\left \\lbrace (x, y) : 0 \\leq x, \\, y \\leq 60 \\right \\rbrace \\\\ \\\\ f_{X, Y} &=& f_X \\cdot f_Y \\, = \\, \\dfrac{1}{3600} \\cdot \\mathcal{I}_{\\Omega}(x, y) \\end{array}$")
                        with cright:
                            st.write("Therefore")
                            st.write(r"$\qquad \begin{array}{ccl}  \mathbb{E}[ | X - Y | ] &=& \dfrac{1}{3600} \displaystyle \int_0^{60} \int_0^{60} |x - y| \, dx \, dy \\ \\  &=& \dfrac{1}{3600} \displaystyle \int_0^{60} \left[ \int_0^y (y-x) \, dx \; + \; \int_y^{60} (x-y) \, dx \right] dy \\ \\ &=& \dfrac{1}{3600} \displaystyle \int_0^{60} \, \left( y^2 \, - \, 60y \, + \, 1800 \right) dy \quad = \quad 20 \end{array}$")
                            st.success("Hence, the average (expected) distance between them is 20.")

        with st.expander('**:green[Câu 3]**'):
            c1, c2 = st.columns([1.2, 2], gap='large')
            with c1:
                st.write(r"""
                            You need to forecast a number that will be drawn from a continuous uniform distribution between $0$ and $60$. 
                            - You will be charged $3$ dollars for every unit you **:blue[overestimate]** (so if the number is $10$ and you say $12$, then you will be charged $2 * 3 = 6$ dollars), and you will be charged $1$ dollar for every unit you **:red[underestimate]**. 
                            - If you forecast correctly, then you will not be charged at all. 
                            
                            What number should you forecast to minimize your expected cost?
                        """)
                trig_key = f"see_answer_{level}_{topic}_3"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    with c2:
                        st.write('**:green[SOLUTION]**')
                        cleft, cright = st.columns([2, 3.2], gap='medium')
                        with cleft:
                            st.write("""
                                        - Let $X$ ~ Unif(0, 60) be rvrs of the forecasted number. 
                                        - Then $Y$ is the rvrs of the amount of money corresponded to $X$, and hence
                                    """)
                            st.latex(r"Y = \begin{cases} 3 * (X - t) \; \text{if} \;  t \in (0, x) \\ 1 * (t - X) \; \text{if} \; t \in  (x, 60) \end{cases}")
                            st.write('rvrs meant random variable')
                        with cright:
                            st.write("Hence,")
                            st.write(r"$\qquad \begin{array}{rcl} \mathbb{E}Y &=& \displaystyle \dfrac{1}{60} \left( \int_0^x 3(x-t)dt + \int_x^{60} (t-x) dt  \right) \\ \\ &=& \dfrac{x^2 - 30 x + 900 }{60} \quad = \quad \boxed{\dfrac{(x-15)^2}{60} + 22.5}  \end{array}$") 
                            st.success(r"So $\mathbb{E}Y$ attains minimum at $22.5$ when $x = 15$")

        with st.expander('**:green[Câu 4]**'):
            c1, c2 = st.columns([1, 2.88], gap='medium')
            with c1:
                st.write(r"""
                            Assume that one can flip a fair coin once every second and will do so for $100$ years without stopping. 
                            
                            **:blue[True]** or **:red[false]**: one will not observe a sequence of $100$ consecutive heads with $99.99$ \% probability.
                        """)
                trig_key = f"see_answer_{level}_{topic}_4"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    with c2:
                        st.write('**:green[SOLUTION]**')
                        cleft, cright = st.columns([1.8, 3.2], gap='medium')
                        with cleft:
                            st.write(r"Generally, we have the expectation to get $K$-`consecutive Heads` is")
                            st.write(r"$\qquad \mathbb{E} [ K \text{ consecutive } H ] = 2^{K + 1} - 2$")
                            st.write(r"For $N$ trials is 100 years with frequency = $1$ seconds, that is")
                            st.write(r"$\qquad \begin{array}{rcl} N &=& 100 * 365.25 * 24 * 3600 \\ \\ & \approx & 3.15 \cdot 10^9 \end{array}$")
                        with cright:
                            st.write("Therefore")
                            st.write(r"$\qquad \qquad P[ \text{at least } K \text{ consecutive } H \text{ in } 100 \text{ years} ] \approx 1 - e^{-\lambda}$")
                            st.write(r"where $\lambda = 2^{-K} \cdot (N - K + 1)$")
                            st.success("Hence, the statement `one will not observe a sequence of 100 consecutive heads with 99.99% probability` is the complement of the event above, hence this is True")

        with st.expander('**:green[Câu 5]**'):
            st.write(r"""
                        When flipped, a biased coin has a probability of $0.9$ for heads. 
                        If you get \$ $1$ for heads and lose \$ $10$ for tails, what is your expected wealth after $10$ tosses?
                    """)
            options = ["A. One cannot know from the given information.", "B. Expected wealth < 0", 
                        "C. Expected wealth = 0", "D. Expected wealth > 0"]
            columns = st.columns([3.2, 1.8, 1.9, 1.8], gap='small')
            for idx, text in enumerate(options):
                with columns[idx % 4]:
                    st.write(text)
            trig_key = f"see_answer_{level}_{topic}_5"
            see_answer = st.button("Xem lời giải", key=hash(trig_key))
            c1, c2 = st.columns([2, 1.2], gap='medium')
            with c1:
                st.write('**:green[SOLUTION]**')
                if see_answer:
                    with c1:
                        st.write("Let")
                        st.write(r"- $X_k$ be the indicator random variable for getting a Head on the $k-$`th toss`, that meant")
                        st.write(r"$\qquad \qquad \qquad \qquad \qquad \qquad \qquad \qquad \qquad X_k \sim \mathcal{B}(1, 0.9)$")
                        st.write(r"- $Y_k$ be the payoff on the $k-$`th toss`. Then the `expected payoff` for a `single toss` is:")
                        st.write(r"$\qquad \qquad \qquad \qquad \begin{array}{ccl} \mathbb{E} Y_k &=& \underbrace{\mathbb{E} \left[ Y_k | X_k = 1 \right]} \cdot \underbrace{P(X_k = 1)} +\underbrace{ \mathbb{E} \left[ Y_k | X_k = 0 \right]} \cdot \underbrace{P(X_k = 0)} \\ &=& \qquad \, 1 \qquad \cdot \qquad (0.9) \qquad + \quad (-10) \qquad \cdot \quad (0.1) &=& -0.1 \end{array}$")
                    with c2:
                        st.write(" ")
                        st.write(" ")
                        st.write("Since the tosses are `independent`, after 10 tosses the expected total payoff is:")
                        st.latex(r" \mathbb{E} \left[ \sum_{k=1}^{10} Y_k \right] \, = \, \sum_{k=1}^{10} \mathbb{E} \left( Y_k \right) \, = \, 10 \cdot \left[ \mathbb{E}\left( Y_1 \right) \right] \, = \, - 1 ")
                        st.success("Therefore, the right answer must be '**B**', i.e, `Expected wealth < 0` .")

        with st.expander('**:green[Câu 6]**'):
            c1, c2 = st.columns([1, 3.2], gap='medium')
            with c1:
                st.write("""
                            - There are :green[4 green] and :red[60 red] apples in a basket. 
                            - They are removed one-by-one, :orange[without replacement], until all :green[4 green ones] are extracted.

                            What is the **expected number of apples** that will be left in the basket?
                        """, unsafe_allow_html=True)
                trig_key = f"see_answer_{level}_{topic}_6"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    with c2:
                        st.write('**:green[SOLUTION]**')
                        st.write(" Generally, the expected number of apples drawn defined as")
                        st.latex(r" \dfrac{ \text{(number of green apples drawn)} \cdot \text{( 1 + total apples )} }{ 1 + \text{ [ number of green apples drawn ] } } ") 
                        st.write(r"In this question, we have the `total number of apples` is $64$, so the expected number of apples drawn will be $ \dfrac{4 \cdot (1 + 64)}{4 + 1} = 52$")
                        st.success(r"Therefore, the **expected number of apples** that will be **left** in the basket is $64 - 52 = 12$")

        with st.expander('**:green[Câu 7]**'):
            c1, c2 = st.columns([1, 2.88], gap='medium')
            with c1:
                st.write("""
                            There are :green[4 green] and :red[60 red] apples in a basket. 
                            They are removed one-by-one, `without replacement`, until all :green[4 green ones] are extracted. 

                            What is the **expected number of :red[red apples]** that will be left in the basket?
                        """, unsafe_allow_html=True)
                trig_key = f"see_answer_{level}_{topic}_7"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    with c2:
                        st.write('**:green[SOLUTION]**')
                        st.write("In Question 6 (level easy) above, we have found that the **:blue[expected number of apples]** :blue[that will be] **:orange[left]** :orange[in the basket] is")
                        st.latex('64 - 52 = 12')
                        st.success("The number of apples remaining is $12$ which is also the **number of red apples left** since all the green apples has been drawn.")

        with st.expander('**:green[Câu 8]**'):
            c1, c2 = st.columns([1, 2.88], gap='large')
            with c1:
                st.write(r"""
                            The height of men (in inches) in the US is approximately normally distributed with mean 
                            $68$ inches and standard deviation of $5$ inches. 
                            
                            $\diamond$ (a) A door frame manufacturer wants to build door frames such that only $2$ \% of all men have to duck their head when walking through the door. 
                            How high does the door frame need to be? 

                            $\diamond$ (b) The weight of men in the US has mean $168$ pounds with standard deviation $25$ pounds. 
                            - The correlation between weight and height is $0.35$. What conclusions can you make if the correlation were $-0.5$? 
                            - What is your best guess of a man’s height if you are told that he weighs $160$ pounds?
                        """, unsafe_allow_html=True)
                trig_key = f"see_answer_{level}_{topic}_8"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    with c2:
                        st.write(r'''
                                    **:green[SOLUTION]**

                                    a. To find the height corresponding to the top $98\%$, we first need to find the Z-score that corresponds to the `98th percentile` of the normal distribution. The Z-score for the 98th percentile can be found using a standard normal table or a calculator.

                                    For any normal distribution $Z \sim \mathcal{N}(\mu, \sigma)$ where $\mu=68$ and $\sigma=5$; then the 98th percentile is approximately $z_{0.98} \approx 2.054$; which implies
                                ''')
                        st.write(r"$\qquad \qquad \qquad \qquad \qquad \qquad \qquad \qquad \qquad \qquad \qquad \qquad h = \mu \; + \; \sigma \, * \, z_{0.98} \; \approx \; 78.27$")
                        st.success(r"Hence, the door frame need to be $78.27$ inches.")
                        st.write("b. From these assumptions, we have")
                        st.write(r"$\qquad \qquad \qquad \qquad \qquad \qquad \qquad \qquad \quad \rho_{(W, H)} \, = \, 0.35 \quad \mu_H = 68 \quad \sigma_H = 5 \quad \sigma_W = 25 \quad \mu_W = 168$")
                        st.write("which implies that")
                        st.write(r"$\qquad \qquad \qquad \qquad \qquad \qquad \qquad \qquad \quad \mathbb{E}[ H | W = 160 ] = μ_H + ρ * (σ_H / σ_W) * (160 - μ_W) = 67.44$")
                        st.success("Moreover, if 𝜌 = − 0.5 then `the more weight you are then the less height you get` is not realistic")

        with st.expander('**:green[Câu 9]**'):
            c1, c2 = st.columns([0.9, 2.88], gap='medium')
            with c1:
                st.write("""
                            We have 3 random variables $A$, $B$, $C$ with 
                            
                            $\\qquad \\qquad \\begin{cases} \\text{ corr}(A, B) = 0.9 \\\\ \\text{ corr}(B, C) = 0.8 \\end{cases}$ 
                            
                            Is it possible if 
                            
                            $\\qquad \\qquad \\quad \\text{corr}(A, C) = 0.1$?
                        """, unsafe_allow_html=True)

                trig_key = f"see_answer_{level}_{topic}_9"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    with c2:
                        st.write('**:green[SOLUTION]**')
                        cleft, cright = st.columns([1, 3], gap='medium')
                        with cleft:
                            st.write(r"By contradiction, suppose")
                            st.write(r'$\qquad \qquad \rho_{A, C} \, = \, 0.1$')
                            st.write('then the :blue[correlation-matrix] becomes')
                            st.write(r"$\qquad \quad \left[ \begin{array}{ccc} 1 & 0.9 & 0.1 \\  0.9 & 1 & 0.8 \\ 0.1 & 0.8 & 1 \end{array} \right]$")
                        with cright:
                            st.write(r"""
                                        We have:
                                        - This matrix (3x3) has determinant equals to $-0.316 < 0$
                                        - Also, the upper-left (2x2) of the correlation matrix has determinant $1 - 0.9^2 = 0.19 > 0$
                                        - All elements on the diagonal equal to $1 > 0$
                                    """)
                            st.success("Hence, this correlation matrix is **not positive define** and **0.1 is impossible** the correlation of $A$ & $C$")

        with st.expander('**:green[Câu 10]**'):
            c1, c2 = st.columns([1, 3.5], gap='large')
            with c1:
                st.write("""
                            - You have 2 coins, one of which is **faulty**: :red[it has a head on both sides]. 
                            - You randomly draw a coin, and, without examining it, toss it 5 times. As it happens, you get 5 heads in a row. 
                            
                            What’s the **probability** that it’s the **faulty** one?
                        """, unsafe_allow_html=True)
                trig_key = f"see_answer_{level}_{topic}_10"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    with c2:
                        st.write('**:green[SOLUTION]**')
                        cleft, cright = st.columns([3, 4], gap='medium')
                        with cleft:
                            st.write(r"We denote $F, N$ respectively if the selected coin is **Fault** or **Normal**, we have")
                            img_path = Path(__file__).parent / "assets" / "XsTk/easy" / f"pic_10.png"
                            if img_path.exists():
                                st.image(img_path)

                            st.write(r"**GOAL**: Find $\boxed{P(F | 5H)}$")
                        with cright: 
                            st.write("By the given assumptions, we obtain")
                            st.write(r"$\qquad \qquad \qquad P( 5H ) = P( 5H | F ) \cdot P(F) + P( 5H | N ) \cdot P( N ) = \dfrac{33}{64}$")
                            st.success("Apply Bayes 's theorem, we obtain")
                            st.write(r"$\qquad \qquad \qquad \qquad \qquad P[F | 5H] = \dfrac{P( 5H | F) \cdot P( F ) }{P(5H)} = \dfrac{32}{33}$")

        with st.expander('**:green[Câu 11]**'):
            c1, c2 = st.columns([1, 2.44], gap='medium')
            with c1:
                st.write(r'''
                        - When flipped a biased coin has a probability of $0.99$ for :blue[Heads]. 
                        - You will receive \$1 for $\color{Blue} H$ and lose \$100 for $\color{Red} T$. 
                        
                        What is your expected wealth after $4500$ tosses?
                        ''')
                trig_key = f"see_answer_{level}_{topic}_11"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    with c2:
                        st.write('**:green[SOLUTION]**')
                        st.write("The expected-payoff for each turn will be")
                        st.latex(r"\mathbb{E} Y_k \; = \; \underset{- \, \$ \; 100}{\underbrace{\mathbb{E}[Y_k | X_k = T]}} \cdot \underset{0.01}{\underbrace{P(X_k = T)}} \, + \, \underset{\$ \;1}{\underbrace{\mathbb{E}[Y_k | X_k = H]}} \cdot \underset{0.99}{\underbrace{P(X_k = H)}} \; = \; -0.01 \qquad \forall \; k ")
                        st.success(r"So the expected wealth after $4500$ tosses is $\boxed{\mathbb{E} \left( \sum_{k=1}^{4500} Y_k \right) \; = \; 4500 \cdot \mathbb{E} Y_k = -45}$")

        with st.expander('**:green[Câu 12 (In a cave)]**'):
            c1, c2 = st.columns([1, 2.44], gap='medium')
            with c1:
                st.write("""
                            You are trapped in a dark cave with 3 indistinguishable exits on the walls. 
                            - One of the exits takes you :blue[3 hours] to travel and takes you outside. 
                            - One of the other exits takes :orange[1 hour] to travel and the other takes :red[2 hours], but both drop you **back in the original cave** through the ceiling, which is unreachable from the floor of the cave. 
                            - You have no way of marking which exits you have attempted. 
                        
                            What is the expected time it takes for you to get outside?
                        """, unsafe_allow_html=True)
                _, c, _ = st.columns([1,2,1])
                with c:
                    trig_key = f"see_answer_{level}_{topic}_12"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                if see_answer:
                    st.write('**:green[SOLUTION]**')
                    cleft, cright = st.columns([1, 2.1], gap='medium')
                    with cleft:
                        st.write(r"""
                            We denoted 3 exits is $A$, $B$, $C$ where $A$ is the **:blue[right exit]**
                            
                            Then we have:

                            - P(A) = P(B) = P(C) = 1/3
                            - E[ escape | A ] = 3
                            - E[ escape | B ] = 2 + E( escape )
                            - E[ escape | C ] = 1 + E( escape )
                        """)
                    with cright:
                        st.write(r"$\quad$ By conditional expectation; we have")
                        st.latex(r" \begin{array}{rccl} \mathbb{E}(X) &=& \mathbb{E}(X|A)*P(A) + \mathbb{E}(X|B)*P(B) + \mathbb{E}(X|C)*P(C) \\ \\ &=& \dfrac{1}{3} \cdot ( 3 + (2 + \mathbb{E}X) + (1 + \mathbb{E}X) ) \quad = \quad \dfrac{6 + 2 \cdot \mathbb{E}X}{3} \end{array} ")
                        st.write('or')
                        st.write(r'$\qquad \qquad \qquad \qquad \qquad \qquad \quad \quad \quad \mathbb{E}(X) \, = \, 2 + \dfrac{2}{3} \cdot \mathbb{E}(X)$')
                        st.success(r"Hence $\mathbb{E}X = 6$")

        with st.expander('**:green[Câu 13]**'):
            c1, _, c2 = st.columns([1.21, 0.2, 4.11], gap='small')
            with c1:
                st.write(r"""
                            A fair coin is tossed $n$ times. 
                            
                            What is the **expected product** of the **:blue[number of heads]** and the **:red[number of tails]**?
                        """)
                _, c, _ = st.columns([1, 2.44, 1])
                with c:
                    trig_key = f"see_answer_{level}_{topic}_13"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                if see_answer:
                    cleft, _, cright = st.columns([5, 0.45, 6.4])
                    with cleft:
                        st.write(r'''
                                    **:green[SOLUTION]**

                                    Đặt $X_1, \ldots, X_n$ là các BNN đại diện cho kết quả của việc tung đồng xu với:
                                    - $X_i = 1$ nếu lần tung thứ $i$ nhận kết quả là mặt $H$
                                    - $X_i = 0$ nếu lần tung thứ $i$ nhận kết quả là mặt $T$
                                    - $P(X_i \, = \, 1) \; = \; \tfrac{1}{2}$ vì đồng xu là công bằng (fair coin)

                                    và

                                    $\qquad \qquad \qquad \quad S_n \; = \; \displaystyle \sum_{i=1}^n X_i$

                                    là tổng số mặt $H$ nhận được sau $n$ lần tung.
                                ''')
                    with cright:
                        st.write(r"""
                                    Khi đó 
                                    
                                    $\qquad \qquad \qquad X_i \sim \mathcal{B}\left( 1, p=\tfrac{1}{2} \right) \;$ và $\; S_n \sim \mathcal{B}\left( n, p=\tfrac{1}{2} \right)$

                                    dẫn đến

                                    $\quad \quad \begin{cases} \, \mathbb{E} S_n \; = \; np \; = \; \dfrac{n}{2} \\[6pt] \, \mathbb{E} S_n^2 \; = \; \text{Var}S_n + (\mathbb{E} S_n)^2 \; = \; np(1-p)+(np)^2 \; = \; \dfrac{n(n+1)}{4} \end{cases}$

                                    Bài toán này cần tính 
                                    
                                    $\qquad \qquad \begin{array}{rcl} \mathbb{E}\left[ S_n \cdot(n-S_n) \right] &=& \mathbb{E} \left( n S_n - S_n^2 \right) \\[3pt] &=& n \cdot ( \mathbb{E} S_n ) \; - \; \mathbb{E} \left( S_n^2 \right) \\[3pt] &=& \dfrac{n^2}{2} - \dfrac{n(n+1)}{4} \; = \; \dfrac{n(n-1)}{4} \end{array}$
                                """)

        with st.expander('**:green[Câu 14]**'):
            c1, c2 = st.columns([1.21, 4.11], gap='medium')
            with c1:
                st.write(r"""
                            Let $N$ be a random variable whose values are positive integers. 
                            
                            Prove that

                            $\qquad \quad \mathbb{E}[N] \; = \; \displaystyle \sum_{k=1}^{\infty} P(N \geq k)$
                        """)
                _, c, _ = st.columns([1, 2, 1])
                with c:
                    trig_key = f"see_answer_{level}_{topic}_14"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                if see_answer:
                    cleft, _, cright = st.columns([8, 0.2, 9])
                    with cleft:
                        st.write(r"""
                                    **:green[SOLUTION]**

                                    By definition,

                                    $\qquad \qquad \qquad \mathbb{E}[N] \; = \; \displaystyle \sum_{k=1}^{\infty} k \cdot P(N = k)$

                                    We replace the term $k \cdot P(N = k)$ in the equation above with $k$ terms, each being equal 
                                    to $P(N = k)$. 
                                    
                                    With this modification, the equation becomes

                                    $\quad \begin{array}{rcl} \mathbb{E}[N] &=& \quad P[N=1] \\[3pt] & & + \; P[N=2] \; + \; P[N=2] \\[3pt] & & + \; P[N=3] \; + \; P[N=3] \; + \; P[N=3] \\[3pt] & & \quad \qquad \vdots \qquad \qquad \qquad \vdots \qquad \qquad \quad \vdots \qquad \quad \ddots \end{array}$
                                """)
                    with cright:
                        st.write("")
                        st.write(r"""
                                    We have:

                                    - the sum of the probabilities in the first column of the expression above is equal to $P(N > 0)$
                                    - Similarly, the sum of the probabilities in the second column is equal to $P(N > 1)$,
                                    - and, so on

                                    Thus,

                                    $\qquad \qquad \mathbb{E}[N] \; = \; P[N > 0] \, + \, P[N > 1] \, + \, P[N > 2] \, + \, \ldots$

                                    Therefore,

                                    $\qquad \qquad \qquad \qquad \quad \mathbb{E}[N] \; = \; \displaystyle \sum_{k=1}^{\infty} P(N \geq k)$
                                """)

        with st.expander('**:green[Câu 15]**'):
            c1, c2 = st.columns([1, 2], gap='medium')
            with c1:
                st.write("""
                            Is it possible to have two non-fair $6$-sided dice, with sides numbered $1$ through $6$, 
                            with a :blue[uniform sum probability]?
                        """)

        with st.expander('**:green[Câu 16]**'):
            c1, c2 = st.columns([1, 2], gap='medium')
            with c1:
                st.write("""
                            There are :green[$1000$ green balls] and :red[$3000$ red balls] in container $A$, 
                            and :green[$3000$ green balls] and :red[$1000$ red balls] in container $B$. 
                            
                            - You take half of the balls from $A$ at random and transfer them to $B$. 
                            - Then you take one ball from $B$ at random. 
                            
                            What is the probability that this ball is green?
                        """)

    elif level == 'Trung bình':
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns([1.21, 2.88], gap='large')
            with c1:
                st.write("In a sequence of fair coin tosses, what is the probability $P$ of getting **:blue[HHH]** before **:red[THH]**?")
                c1l, c1r = st.columns(2)
                with c1l:
                    st.write(r"""
                                - A. $0 < P < 0.08$
                                - C. $0.11 < P < 0.14$
                                - E. $0.2 < P < 1$
                            """)
                with c1r:
                    st.write(r"""
                                - B. $0.08 < P < 0.11$
                                - D. $0.14 < P < 0.2$
                            """)
                _, c, _ = st.columns([1.21, 2, 1])
                with c:
                    trig_key = f"see_answer_{level}_{topic}_1"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))

            with c2:
                if see_answer:
                    with c1:
                        img_path = Path(__file__).parent / "assets" / "XsTk/medium" / f"pic_01.png"
                        if img_path.exists():
                            st.image(img_path)                        
                    cleft, _, cright = st.columns([3, 0.1, 2.5])
                    with cleft:
                        st.write("**:green[SOLUTION]**")
                        st.write("We need to determine")
                        st.latex(r" P( \text{HHH occurs before THH} ) ")
                        st.write("Now, apply `Markov-chain` with these following notations")
                        st.latex(r" \left \lbrace \begin{array}{rclccc} \mu_{\text{HHH}} &=& 1 \qquad [\text{winner}] &, & \mu_{\text{THH}} &=& 0 \\ \\ \mu_{S} &=& \frac{1}{2} \mu_T + \frac{1}{2} \mu_H \\ \\ \mu_H &=& \frac{1}{2} \mu_T + \frac{1}{2} \mu_{HH} & , &\mu_T &=& \frac{1}{2} \mu_T + \frac{1}{2} \mu_{TH} \\ \\ \mu_{HH} &=& \frac{1}{2} \mu_{T} + \frac{1}{2} \mu_{\text{HHH}} & , & \mu_{TH} &=& \frac{1}{2} \mu_{T} + \frac{1}{2} \mu_{\text{THH}} \end{array} \right. ")
                    with cright:
                        st.write("So, we obtain")
                        st.latex(r" \mu_S = \frac{1}{8} = 0.125 ")
                        st.write("where")
                        st.latex(r" \begin{array}{rcl} S_0 & : & \text{starting state} \\ \text{H, T} \ldots, \text{HHH, THH} &:& \text{state to transit} \end{array} ")
                        st.write("and")
                        st.latex(r"\begin{array}{rcl}  \mu_{\text{HHH}} &=& P\left( X_n = \text{HHH}, X_{n-1} = \text{HHH} \right) \\ \mu_{\text{THH}} &=& P\left( X_n = \text{THH}, X_{n-1} = \text{THH} \right) \end{array}")
                        st.success("The final answer is C")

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

        with st.expander('**:green[Câu 11]**'):
            c1, c2 = st.columns([1, 2.5], gap='medium')
            with c1:
                st.write('Let a random point inside the unit disk, what is means')

        with st.expander('**:green[Câu 12]**'):
            c1, c2 = st.columns([1, 2.5], gap='medium')
            with c1:
                st.write('''
                            You roll a fair $n$-sided die repeatedly and sum the outcomes. 
                            
                            What is the expected number of rolls until the sum is a multiple of $n$ for the first time?
                        ''')

    elif level == 'Khó':
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns([0.8, 2.88], gap='medium')
            with c1:
                st.write("""
                            Triangle $ABC$ has sides of length 45, 60, and 75. Place a point $D$ randomly and uniformly inside the triangle. 

                            What is the expected value of the sum of perpendicular distances from point D to the triangle's three sides?
                        """)
                trig_key = f"see_answer_{level}_{topic}_1"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))

                if see_answer:
                    st.write('**:green[SOLUTION]**')
                    img_path = Path(__file__).parent / "assets" / "XsTk/hard" / f"pic_01.png"
                    if img_path.exists():
                        st.image(img_path)
                    with c2:
                        cleft, cright = st.columns([2, 3], gap='medium')
                        with cleft:
                            st.write("**Reminders**")
                            st.write("- `Distance from a point to a line`")
                            st.write(r"For any point $D \left( x_0, y_0 \right)$ and line $\Delta: a x + by + c = 0$, then")
                            st.latex(r" d(D, \Delta) = \frac{ \Big\vert a x_0 + b y_0 + c \Big\vert }{\sqrt{a^2 + b^2}} ")
                            st.write("- `Expectation of any equation w.r.t uniform rvs`")
                            st.latex(r" \mathbb{E}_{\Omega (x, y)} f(x, y) \; = \; \dfrac{1}{\vert \Omega(x, y) \vert} \iint_{\Omega} f(x, y) \, dx \, dy ")
                            st.write(r"Suppose that we have $D(x, y)$ inside the `triangle` where $A(0, 0), B(0, 45)$ and $C(60, 0)$, then we must to determine the `GOAL`:")
                            st.latex(r" \mathbb{E}_{\Omega} \left( x + y + d(D, \Delta) \right) ")
                            st.write("where")
                            st.latex(r"\Omega = (ABC) = \lbrace (x, y) : 0 \leq x \leq 60, \; 0 \leq y \leq \Delta \rbrace")
                        with cright:
                            st.write("Here, we have")
                            st.latex(r" \Delta \; : \; 3x - 4 y - 180 = 0 ")
                            st.write("which implies that")
                            st.latex(r"  d(D, \Delta) = \left \vert \dfrac{3x + 4y - 180 }{\sqrt{3^2 + 4^2}} \right \vert = 36 - \frac{3}{5} x - \frac{4}{5} y \qquad \forall D(x, y) \in ( ABC ) ")
                            st.write("Therefore")
                            st.latex(r" \begin{array}{ccl}  \mathbb{E}_{\Omega} \left( x + y + d(D, \Delta) \right) &=& \mathbb{E}_{\Omega} \left[ x + y + \left( 36 - \frac{3}{5}x - \frac{4}{5} y \right) \right] \\ &=& 36 \quad + \quad \dfrac{1}{5} \cdot \mathbb{E}_{\Omega} \left( 2x + y \right) \\ &=& 36 + \dfrac{1}{5} \cdot \dfrac{1}{S_{ABC}} \displaystyle \int_0^{60} \int_0^{\frac{1}{4}(180 - 3x)} (2x+y) \, dy \, dx \\ \\ &=& 36 + \dfrac{1}{5} \cdot \dfrac{1}{1350} \displaystyle \underset{74250}{\underbrace{\int_0^{60} \left[ 90x - \frac{3}{2}x^2 + \dfrac{(180 - 3x)^2}{32} \right] dx}} \; = \; 47 \end{array} ")
                            st.success("Hence, the final result is 47.")

        with st.expander('**:green[Câu 2]**'):
            c1, c2 = st.columns([1.21, 2.44], gap='large')
            with c1:
                st.write("""
                            Three `riflemen` $A$, $B$, and $C$ take turns shooting at a target. 
                            - The first rifleman to hit the target gets 2002 dollars. 
                            - $A$ shoots first, $B$ second, and $C$ third, after which the cycle repeats again with $A$, 
                            until one of the riflemen hits the target. 
                            - Each hits the target with probability 0.5. 

                            What is rifleman $A$'s `expected winnings` in dollars?                
                        """, unsafe_allow_html=True)
                trig_key = f"see_answer_{level}_{topic}_2"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    st.write('**:green[SOLUTION]**')
                    st.write(" Firstly, we denote that:")
                    st.write(r"- $W_n^A, W_n^B, W_n^C$ are respectively the events that players $A, B$, and $C$ hit the target on the $n-$`th turn`.")
                    st.write(r"- $L_n^A, L_n^B, L_n^C$ are respectively the events that players $A, B$, and $C$ have **consecutively lost the previous $n$ rounds**.") 
                    st.write("By these notation and the given assumptions, we obtain")
                    st.write(r"$\qquad \qquad P\left( W_n^X \right) \, = \frac{1}{2}, \quad P \left( L_n^X \right) \, = \, \left( \frac{1}{2} \right)^n \;$")
                    st.write(r'$\qquad \qquad \qquad \qquad \qquad \qquad \quad \quad \forall n \in \mathbb{N} , X \in \lbrace A, B, C \rbrace.$')
                    with c2:
                        st.write(r"- For player $A$ to secure victory in any given $k-$`th round`, players $B$ and $C$ must have lost in all preceding rounds; that is,")
                        st.latex(r" \begin{array}{ccl} P(A \text{ win}) &=& P\left[ \bigcup_{n=1}^{\infty} \left( W_n^A \; \cap \; L_{n-1}^A \; \cap \; L_{n-1}^B \; \cap \; L_{n-1}^C \right)\right] \\ \\ &=& \displaystyle \sum_{n=1}^{\infty} \left[ P\left( W_n^A \right) \cdot P\left( L_{n-1}^A \right) \cdot P\left( L_{n-1}^B \right) \cdot P\left( L_{n-1}^C \right) \right] \\ \\ &=& \displaystyle \sum_{n=1}^{\infty} \left[ \quad \frac{1}{2} \quad \cdot \quad \left(  \frac{1}{2} \right)^{n-1} \cdot \left(  \frac{1}{2} \right)^{n-1}\cdot \left(  \frac{1}{2} \right)^{n-1} \right] &=& \dfrac{1}{2} \displaystyle \cdot \sum_{k=0}^{\infty} \frac{1}{8^k} &=& \dfrac{1}{2} \cdot \dfrac{1}{1 - \frac{1}{8}} &=& \dfrac{4}{7} \end{array} ")
                        st.write("Likewise,")
                        st.latex(r" \begin{array}{ccl}  P(B \text{ win}) &=& P\left[ \bigcup_{n=1}^{\infty} \left( W_n^B \; \cap \; L_{n}^A \; \cap \; L_{n-1}^B \; \cap \; L_{n-1}^C \right)\right] \\  &=& \displaystyle \sum_{n=1}^{\infty} \left[ P\left( W_n^B \right) \cdot P\left( L_{n}^A \right) \cdot P\left( L_{n-1}^B \right) \cdot P\left( L_{n-1}^C \right) \right] \\ &=& \displaystyle \sum_{n=1}^{\infty} \left[ \quad \frac{1}{2} \quad \cdot \quad \left(  \frac{1}{2} \right)^{n} \cdot \left(  \frac{1}{2} \right)^{n-1}\cdot \left(  \frac{1}{2} \right)^{n-1} \right] &=& \dfrac{1}{4} \displaystyle \cdot \sum_{k=0}^{\infty} \frac{1}{8^k} &=& \dfrac{2}{7} \\ \\ P(C \text{ win}) &=& P\left[ \bigcup_{n=1}^{\infty} \left( W_n^C \; \cap \; L_{n}^A \; \cap \; L_{n}^B \; \cap \; L_{n-1}^C \right)\right] \\ &=& \displaystyle \sum_{n=1}^{\infty} \left[ \quad \frac{1}{2} \quad \cdot \quad \left(  \frac{1}{2} \right)^{n} \cdot \left(  \frac{1}{2} \right)^{n}\cdot \left(  \frac{1}{2} \right)^{n-1} \right] &=& \displaystyle \sum_{n=1}^{\infty} \frac{1}{8^n} &=& \dfrac{1}{7} \end{array} ")
                        st.write(r"So the **:green[expected winnings (in dollars)]** that **player $A$** was $\color{Green} \boxed{2002 \cdot P(A \text{ win}) \; \approx \; 1144 }$")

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

        with st.expander('**:green[Câu 7]**'):
            c1, c2 = st.columns([1, 2.5], gap='medium')
            with c1:
                st.write('''
                            Let a random point on a unit circle, and $X$ be the distance between this point to the center. 
                            
                            Find the median and mean of this distance
                        ''')

        with st.expander('**:green[Câu 8]**'):
            c1, c2 = st.columns([1, 2.5], gap='medium')
            with c1:
                st.write('''
                            If $x_1, x_2, \\ldots, x_9$ is a random arrangement of numbers $1, 2, \\ldots, 9$ around a circle, 
                            what is the probability that 

                            $\\qquad \\qquad \\qquad \\qquad \\quad \\displaystyle \\sum_{i=1}^9 |x_{i+1} - x_i|$ 

                            is minimized? (Here, $x_{10} = x_1$.)
                        ''')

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
            c1, c2 = st.columns([1, 2.44], gap='medium')
            with c1:
                st.write("""
                            - A bug crawls along the edges of a regular tetrahedron ABCD with edges length 1. 
                            - It starts at A and at each vertex chooses its next edge at random (so it has a 1/3 chance of going back along the edge it came on, and a 1/3 chance of going along each of the other two). 
                            
                            Find the **probability** that after it has crawled a distance 7 it is again at A.
                        """, unsafe_allow_html=True)
                trig_key = f"see_answer_{level}_{topic}_2"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    st.write('**:green[SOLUTION]**')
                    st.write("Suppose that the bug is starting at $A$")

                    img_path = Path(__file__).parent / "assets" / "XsTk/ehar" / f"pic_02.png"
                    _, c, _ = st.columns([1, 2, 1])
                    with c:
                        if img_path.exists():
                            st.image(img_path)

                    with c2:
                        st.write('')
                        st.write('')
                        cleft, cright = st.columns([5, 6], gap='medium')
                        with cleft:
                            st.write("Denote that")
                            st.write(r"- $S_n$ is the be the vertex after $n$ `th step` with distance $n$ since each edge has length 1, and")
                            st.write(r"- $a_n, b_n$ respectively the probability that the bug is on one of $B, C , D$ but starting at $A$ in the first step, that meant")
                            st.latex(r" \begin{array}{ccl} a_n &=& P\left( S_n = A \Big \vert S_0 = A \right) \\ \\ b_n &=& P\left( S_n \in \lbrace B, C, D \rbrace | S_0 = A \right) \end{array} ")
                            st.write("- Clearly, we have")
                            st.latex(r" a_0 \, = \, 1 \; , \qquad b_0 \, = \, 0 \; , \quad a_n \, + \, b_n \, = \, 1 ")
                            st.write(r"- From any `non` $A$ vertex, ($B, C$, or $D$), the bug has $3$ choices and exactly one leads to $A$, so")
                            st.latex(r"  a_{n+1} \; = \; \frac{1}{3} b_n ")
                        with cright:
                            st.write(r"- From $A$, the bug must leave $A$ (probability $1$) to one of $B, C, D$.")
                            st.write(r'$\quad$ Also, from a non-$A$ vertex, it stays in $B,C,D$ with probability $\dfrac{2}{3}$ (going to the other two non-vertices). So')
                            st.latex(r" b_{n+1} \; = \; a_n \, + \, \frac{2}{3} b_n ")
                            st.write(r"Replacing $b_n \; = \; 1 \, - \, a_n$, we obtain")
                            st.latex(r" \left\lbrace \begin{array}{ccl} a_n &=& \dfrac{1}{3} (1 - a_n) \\ \\ a_0 &=& 1 \end{array} \right. ")
                            st.write(r"At **distance $7$**, the probability the bug is back at $A$ is")
                            st.latex(r'\color{Green} \boxed{a_7 \; = \; \frac{182}{729} \; \approx \; 0.24966}')

        with st.expander('**:green[Câu 3]**'):
            c1, c2 = st.columns([1, 2.5], gap='medium')
            with c1:
                st.write('''
                            **Distance in a Circle**

                            Make a random point inside a circle with a radius of 2 meters. Let
                            - D1 be the distance from the point to the center of the circle 
                            - D2 ........................................................... circumference 

                            Let $D = \\min(D1, D2)$. Find the radius $R$ (in centimeters) such that:
                        ''')
                st.write('$\\qquad \\quad 3 * P( D > R)   <  P( D < R )$')

elif topic == 'Hình học':
    if level == "Dễ":
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns([1, 3.5], gap='medium')
            with c1:
                st.write('''
                            Cho thửa đất hình thang $ABCD$ với đáy $AB = 12$ m và $CD = 20$ m. 
                            
                            Trên các cạnh $AD$ và $BC$, lần lượt lấy các điểm $M, N$ sao cho $MN$ song song với các đáy, 
                            đồng thời nó cũng chia $ABCD$ thành $2$ phần có diện tích bằng nhau. 
                            
                            Tính độ dài đoạn $MN$.
                        ''')
                trig_key = f"see_answer_{level}_{topic}_1"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    st.write('**:green[SOLUTION]**')
                    st.write('''
                                Gọi:
                                - $h_1$ và $h$ là lần lượt là chiều cao của các hình thang $ABNM$ và $ABCD$ 
                                - $x = \\dfrac{h_1}{h} \\in (0, 1)$
                                
                                như hình vẽ bên cạnh
                            ''')
                    with c2:
                        cleft, cright = st.columns([1.1, 2.44], gap='small')
                        with cleft:
                            st.write('')
                            st.write('')
                            img_path = Path(__file__).parent / "assets" / "hhoc/easy" / f"hh_01.png"
                            if img_path.exists():
                                st.image(img_path)

                        with cright:
                            st.write('''
                                        Dễ thấy rằng:
                                        
                                        $\\qquad \\qquad \\qquad \\quad \\begin{cases} x = \\dfrac{AM}{AD} = \\dfrac{BN}{BC} \\\\ \\\\ MN = CD \\cdot x + AB \\cdot (1-x) = 8x + 12 \\end{cases}$
                                        
                                        Ta có 
                                        
                                        $\\qquad \\qquad \\quad \\begin{cases} S_{ABNM} = \\dfrac{1}{2}(AB + MN) \\cdot h_1 = \\dfrac{1}{2}(12 + 8x + 12) \\cdot h_1 = (12 + 4x) \\cdot h_1 \\\\ \\\\ S_{ABCD} = \\dfrac{1}{2}(AB + CD) \\cdot h = \\dfrac{1}{2}(12 + 20) \\cdot h = 16h \\end{cases}$

                                        Mặt khác,
                                        
                                        $\\qquad \\qquad \\qquad \\qquad \\qquad \\quad \\dfrac{S_{ABNM}}{S_{ABCD}} = \\dfrac{1}{2} \\quad \\Rightarrow \\quad \\dfrac{3 + x}{4} \\cdot \\dfrac{h_1}{h} = \\dfrac{1}{2}$
                                        
                                        Mà $x = \\dfrac{h_1}{h}$ nên
                                        
                                        $\\qquad \\qquad \\qquad \\qquad \\qquad (x + 3) \\cdot x = 2 \\quad \\Rightarrow \\quad x^2 + 3x - 2 = 0$
                                        
                                        Kết hợp với điều kiện $x \\in (0, 1)$, ta được $x = \\dfrac{-3 + \\sqrt{17}}{2} \\; \\Rightarrow \\; \\boxed{MN = 8x + 12 = 4 \\sqrt{17} \\text{ (m)}}$
                                    ''')
        
        with st.expander('**:green[Câu 2]**'):
            c1, c2 = st.columns([1.21, 2.44], gap='medium')
            with c1:
                st.write('''
                            Let $\\Omega$ be a square-base prymarid. 
                            - Its height is $20$m and rge side of base is $24$m. 
                            - Consider the centroids of the $4$ triangular faces and the center of the base, 
                            which create another prymarid $\\Lambda$ (up-side down) 
                            
                            What is the volumn of $B$?
                        ''')
                trig_key = f"see_answer_{level}_{topic}_2"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))

                if see_answer:
                    st.write("**:green[SOLUTION]**")
                    st.write(r"""
                                Let
                                - $S\left( 0, 0, h \right)$ is the :green[apex] of $\Omega$
                                - $A, B, C, D = \left( \pm \frac{a}{2}, \pm \frac{a}{2}, 0 \right)$ are 4 vertices of the square-base.

                                where: 
                                - $h = 20$ is the height of $\Omega$
                                - $a = 24$ is the length of :blue[square-base]
                            """)
                    with c2:
                        cleft, cright = st.columns([4, 5], gap='medium')
                        with cright:
                            st.write('')
                            st.write('')
                            st.write('')
                            st.write("Then the corresponding `centroids` $A', B', C', D'$ of 4 faces are")
                            st.write("$\\qquad \\qquad \\qquad \\displaystyle \\left( \\pm \\tfrac{a}{3}, 0, \\tfrac{h}{3} \\right) \\quad$  and  $\\displaystyle \\quad \\left( 0, \\pm \\tfrac{a}{3}, \\tfrac{h}{3} \\right)$")
                            st.write("Denote $S'$ be the center of $ABCD$ then $S'(0,0,0)$; and the height of $\\Lambda$ is $h' = \\dfrac{h}{3}$, which leads to")
                            st.write("$\\qquad \\qquad \\qquad A'B' = B'C' = C'D' = D'A' = \\dfrac{2a}{3}$")
                            st.write("and")
                            st.write("$\\qquad \\quad \\quad V_{\\Lambda} = \\frac{1}{3} S_{A'B'C'D'} \\cdot h' = \\dfrac{1}{3} \\cdot \\dfrac{1}{3} \\cdot \\left( \\dfrac{2a}{3} \\right)^2 \\cdot \\dfrac{h}{3} = \\dfrac{2ah^2}{81}$")
                            st.success("Replacing $a=24$ and $h=20$, we obtain $\\boxed{V_{\\Lambda} = \\dfrac{2560}{9} }$")
                        with cleft:
                            img_path = Path(__file__).parent / "assets" / "hhoc/easy" / f"hh_02.png"
                            if img_path.exists():
                                st.image(img_path)

        with st.expander('**:green[Câu 3]**'):
            c1, c2 = st.columns([1, 3])
            with c1:
                st.write("Cho tam giác $ABC$ vuông tại $A$, có $AB=6\\,\\text{cm}$, $AC=8\\,\\text{cm}$. Gọi $H$ là đường cao kẻ từ $A$ và $M$ là trung điểm của $BC$. Tính độ dài đoạn $HM$.")

    elif level == 'Trung bình':
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns([1.21, 2.038], gap='large')
            with c1:
                st.write(''' 
                            - Let $F$ be a transformation of a :blue[plane] where any point $A$ (except the origin) with 
                            **:red[polar coordinate]** $A(r, \\phi)$ is transformed into a point $B = F(A)$ with 
                            :red[polar coordinates] $B (1/r, \\phi)$. 
                            - Let $C$ be the :blue[boundary of a circle] with :orange[radius] $0.5$ and its :orange[center]  
                            being $0.5$ away from the origin.
        
                            What is the shape of $F(C)$?
                        ''')
                trig_key = f"see_answer_{level}_{topic}_1"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))

                if see_answer:
                    st.write('**:green[SOLUTION]**')
                    st.write("- Firstly, remind that the polar-coordinate is defined by")
                    st.write(r"$\qquad \quad A \in \left\{ (r, \phi) : x = x_0 + r \cos \phi \, , \; y = y_0 + r \sin \phi \right\}$")
                    st.write(r"- By the assumption $B = F(A)$, we have")
                    st.write(r"$\qquad \qquad \qquad F(r, \phi) \, = \, \left( 1 / r, \phi \right) \quad \forall r > 0$")

                    img_path = Path(__file__).parent / "assets" / "hhoc/medium" / f"hh_01.png"
                    if img_path.exists():
                        st.image(img_path)

                    with c2:
                        st.write('')
                        st.write('')
                        st.write(r"Hence, the :blue[boundary of a circle $C$], with center $\left( \tfrac{1}{2}, \tfrac{1}{2} \right)$ and radius $0.5$, defined by:")
                        st.latex(r"\color{Blue} \left\{ (x,y) : \left( x - \frac{1}{2} \right)^2 + \left( y - \frac{1}{2} \right)^2 = \frac{1}{4} \right\} ")
                        st.write("then")
                        st.latex(r" \begin{array}{ccl} F(C) &=& \left\{ F(z) : z \in \left\{ (x, y) : \left( x - \frac{1}{2} \right)^2 + \left( y - \frac{1}{2} \right)^2 = \frac{1}{4} \right\} \right\} \\ \\ &=& \left\{ F(t) : t \in \left\{ \left( r, \phi \right) : x=\frac{1}{2} + r\cos \phi \; , \quad y = \frac{1}{2} + r\sin \phi \right\} \right\} \\ \\ &=& \left\{ (1/r, \phi) : r = \frac{1}{2} \; , \quad \phi \in [0, 2\pi]  \right\} \end{array} ")
                        st.success(r"Therefore, $\boxed{F(C) = [0, 2\pi]}$ so this is the straight-line.")

        with st.expander('**:green[Câu 2]**'):
            c1, c2, _ = st.columns([2.88, 4.11, 0.05], gap='large')
            with c1:
                st.write("""
                            - Given a cube $A$, take the centers of all its faces and connect them to form a polyhedron $B$. 
                            - Then, take the centroids (centers) of the faces of B and connect them to form another polyhedron $C$. 
                            
                            What is the **ratio of the volume** of $A$ to the volume of $C$?
                        """)
                trig_key = f"see_answer_{level}_{topic}_2"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))

                if see_answer:
                    img_path = Path(__file__).parent / "assets" / "hhoc/medium" / f"hh_02.png"
                    if img_path.exists():
                        st.image(img_path)
                    with c2:
                        st.write("""
                                    **:green[SOLUTION]**

                                    Denote $ABCD.A'B'C'D'$ be the largest cube outside. Without lossing of generaltity, suppose all 
                                    the vertices of the cube is $(\\pm 1, \\pm 1, \\pm 1)$ as beside
                                """)
                        st.write("- Then, the next shape (octahedron) will have the vertices be")
                        st.latex("(\\pm 1, 0, 0), (0, \\pm 1, 0), (0, 0, \\pm 1) ")
                        st.write("- Finally, the last one is a cube again with these vertices ")
                        st.latex("\\left( \\pm \\tfrac{1}3, \\pm \\tfrac{1}3,  \\pm \\tfrac{1}3 \\right) ")
                        st.success("Since the smaller cube has a side-length = 1/3 of the cube outside, hence $\\boxed{\\dfrac{V_a}{V_c} = 27}$")
                                       
    elif level == 'Khó':
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns([3, 5], gap='large')
            with c1:
                st.write('''
                        - There is a unit cube with :orange[internal mirror faces]. 
                        - A ray is emitted into the cube from one vertex, reflects off four faces (without touching vertices or edges), 
                        and stops at the opposite vertex from which it started. 
                        
                        What is the minimum possible distance the ray travels? 
                        
                        [The answer should be decimal format approximated to 4 digits of precision, i.e. format a.bcd as in 1.234. ]
                        ''')
                l1, r1 = st.columns([1, 2.44])
                with l1:
                    st.write('')
                    st.write('')
                    trig_key = f"see_answer_{level}_{topic}_1"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))

                if see_answer:
                    with r1:
                        img_path = Path(__file__).parent / "assets" / "hhoc/hard" / f"hh_01.png"
                        if img_path.exists():
                            st.image(img_path)

                    with c2:
                        st.write("**:green[SOLUTION]**")
                        st.write("""
                                    Without loss of generality, suppose the ray started at $B$ and escaped at $D'$ 
                                    (See the illustration beside), we have:
                                    - The total distance will be equal to the sum of $5$ segments, and each of these $5$ segments are equal
                                    - The angle $\\widehat{BCD'}$ is a :blue[right angle]
                                    - $AB = AC = ... = a = 1$  (unit cube)

                                    On the plane $(CDD'C')$, take $C_1, \\, D'_3 \\in CD'$. 

                                    From $C_1$ (the point labeled $1$ as in the figure), draw the projections onto $CD$ and $CC'$ 
                                    (denoted $C_{1x}$ and $C_{1y}$ respectively), then:
                                """)
                        st.write("$\\qquad \\qquad \\qquad \\qquad \\qquad \\qquad \\qquad \\qquad \\quad \\quad C_{1x} \\, = \\, C_{1y} \\, = \\, \\dfrac{a}{5} \\, = \\, \\dfrac{1}{5}$")
                        st.write("Now, we have:")
                        st.write("$\\qquad \\qquad \\qquad \\qquad \\qquad \\qquad \\qquad \\qquad CC_1 \\, = \\, \\sqrt{C_{1x}^2 + C_{1y}^2 } \\, = \\, \\dfrac{\\sqrt{2}}{5}$")
                        st.write("which implies that")
                        st.write("$\\qquad \\qquad \\qquad \\qquad \\qquad \\ell_{\\text{ray}} = BC_1 = \\sqrt{ BC^2 + C C_1^2 } = \\sqrt{1 + \\left( \\dfrac{\\sqrt{2}}{5} \\right)^2 } = \\dfrac{\\sqrt{27}}{5}$")
                        st.success("Hence the total length is $\\boxed{\\sqrt{27} \\, \\approx \\, 5.1962}$")

        with st.expander('**:green[Câu 2]**'):
            c1, c2 = st.columns([1.88, 3])
            with c1:
                st.write("""
                            Trong $Oxy$ cho hình chữ nhật $ABCD$ với $I(6; 2)$ là giao điểm 2 đường chéo $AC$ và $BD$. Gọi: 
                            - $M(1;5) \\in AB$ và 
                            - $E$ là trung điểm của $CD$ thuộc đường thẳng $(\\Delta): x+y-5=0$. 
                            
                            Hãy viết phương trình đường thẳng $AB$
                    """)

                trig_key = f"see_answer_{level}_{topic}_2"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))

                if see_answer:
                    st.write("""
                                **:green[SOLUTION]**
                                - Gọi $N$ là điểm đối xứng của $M$ qua $I$ (khi đó $N \\in CD$), suy ra $N(11; -1)$.
                                - Gọi $F$ là điểm đối xứng với $E$ qua $I$ (như vậy $F \\in AB$).

                                Lấy $E(x; y)$; khi đó $\\overrightarrow{IE} = (x-6; y-2)$ và $\\overrightarrow{NE} = (x-11; y+1)$.
                            """)
                    with c2:
                        cleft, cright = st.columns([2, 2.44])
                        with cleft:
                            img_path = Path(__file__).parent / "assets" / "hhoc/hard" / f"hh_02.png"
                            if img_path.exists():
                                st.image(img_path)
                        with cright:
                            st.write("""
                                        Ta thấy rằng $IE \\perp NE$ nên $\\overrightarrow{IE} \\cdot \\overrightarrow{NE} = 0$, tức là 
                                        
                                        $\\qquad \\quad \\qquad (x-6)(x-11) + (y-2)(y+1) = 0$ 
                                        
                                        hay 
                                        
                                        $\\qquad \\qquad \\qquad \\quad x^2 - 17x + y^2 - y + 64= 0$
                                        
                                        Ngoài ra, $E \\in (\\Delta): x+y-5=0$ nên $y = 5-x$; thay nó vào phương trình trên, ta được 
                                        
                                        $\\qquad \\qquad \\qquad \\quad \\quad \\begin{cases}x_1 = 7 \\\\ y_1 = -2 \\end{cases}$ và $\\begin{cases}x_2 = 6 \\\\ y_2 = -1 \\end{cases}$.
                                        
                                        Vậy $E_1(7; -2)$ hoặc $E_2(6; -1)$, suy ra $F_1(5; 6)$ hoặc $F_2(6; 5)$.

                                        Do đó, phương trình đường thẳng $AB$ là $\\boxed{x-4y+19=0}$ hoặc $\\boxed{y=5}$. 
                                    """)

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
            st.write('''
                        Let $A$ is a :red[skew-symmetric] matrix, i.e $A = -A^{T}$. 
                        Prove that $-A^2$ is :blue[symmetric] and :blue[non-negative define] matrix.
                    ''')
            c1, c2 = st.columns([1.21, 2], gap='medium')
            with c1:
                trig_key = f"see_answer_{level}_{topic}_1"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    st.write('**:green[SOLUTION]**')
                    st.write('''
                                Đặt $\\boxed{B = -A^2}$, 
                                - để chứng minh $B$ :blue[đối xứng (symmetric)], tức là

                                $\\qquad \\qquad \\qquad \\qquad \\qquad B = B^T$

                                - để chứng minh $B$ là ma trận :blue[xác định không âm (non-negative define)], tức là

                                $\\qquad \\qquad \\qquad \\qquad x^T B x \\geq 0 \\quad \\forall x \\in \\mathbb{R}^n$
                            ''')
                    with c2:
                        st.write('')
                        cleft, cright = st.columns([4, 5], gap='medium')
                        with cleft:
                            st.write('''
                                        Vì $A$ là skew-symmetric nên $A = -A^T$ và do đó

                                        $\\qquad \\begin{array}{rcl} (A^2)^T &=& (AA)^T \\\\ &=& A^T A^T \\\\ &=& (-A)(-A) \\\\ &=& A^2 \\end{array}$

                                        suy ra

                                        $\\qquad \\quad \\begin{array}{rcl} B^T &=& (-A^2)^T \\\\ &=& -(A^2)^T \\\\ &=& -A^2 \\\\ &=& B \\end{array}$

                                        Như vậy, $B$ đối xứng. 
                                    ''')
                        with cright:
                            st.write(''' 
                                        Mặt khác,

                                        $\\qquad \\qquad x^T B x = x^T (-A^2)x = -(x^T A^2 x)$

                                        mà 

                                        $\\qquad \\qquad \\begin{array}{rcl} x^T A^2 x &=& x^T A(Ax) \\\\ &=& (A^T x)^T (Ax) \\\\ &=& (-Ax)^T (Ax) \\\\ &=& -\\Vert Ax \\Vert^2 \\quad \\leq \\quad 0 \\end{array}$ 

                                        dẫn đến

                                        $\\qquad \\qquad \\qquad \\Rightarrow x^T B x = -x^T A^2 x \\geq 0$ 

                                        nên $B$ non-negative define.
                                    ''')

        with st.expander('**:green[Câu 2]**'):
            c1, c2 = st.columns([1, 2], gap='large')
            with c1:
                st.write('''
                            Let $A$ be an $n \\times n$ matrix, which is :red[skew-symmetric]. 
                            If $n$ is odd, prove that 
                            
                            $\\qquad \\qquad \\qquad \\qquad \\qquad \\quad Ker(A) \\neq \\vec{0}$

                            Remind that $Ker(A)$ is the :red[kernel] or the :red[null-space] of $A$ consisting of
                            all vectors killed by $A$, i.e

                            $\\qquad \\qquad \\qquad \\qquad \\qquad \\lbrace v \\in \\mathbb{R}^n : \\; A v = \\vec{0} \\rbrace$
                        ''')
                trig_key = f"see_answer_{level}_{topic}_2"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))

                if see_answer:
                    with c2:
                        st.write('''
                                    **:green[SOLUTION]**
                                    - Vì $A$ là skew-symmetric, ta có $A^T = -A$.  
                                    - Lấy định thức hai vế:

                                    $$
                                    \\det(A) = \\det(A^T) = \\det(-A) = (-1)^n \\det(A).
                                    $$

                                    Do $n$ lẻ nên $(-1)^n = -1$, suy ra

                                    $$
                                    \\det(A) = -\\det(A) \\quad \\Rightarrow \\quad 2\\det(A) = 0 \\quad \\Rightarrow \\quad \\det(A) = 0.
                                    $$

                                    Vậy $A$ suy biến, tức $\\operatorname{Ker}(A) \\neq \\{\\vec{0}\\}$.
                                ''')

        with st.expander('**:green[Câu 3]**'):
            c1, c2 = st.columns([1, 2])
            with c1:
                st.write('Tìm $m \\in \\mathbb{R}$ để ma trận sau khả nghịch')
                st.write('$\\qquad \\qquad \\left. \\left[ \\begin{array}{ccc} -m & 3 & 5m \\\\ 0 & 1 & 2 \\\\ 1 & 0 & m \\end{array} \\right. \\right]$')

        with st.expander('**:green[Câu 4]**'):
            c1, c2 = st.columns([1, 2])
            with c1:
                st.write('Tìm $m \\in \\mathbb{R}$ để hệ PT sau có vô số nghiệm')
                st.write('$\\qquad \\qquad \\begin{cases} m x_1 + x_2 + x_3 = 1 \\\\ x_1 + m x_2 + x_3 = m \\\\ x_1 + x_2 + mx_3 = m^2 \\end{cases}$')

        with st.expander('**:green[Câu 5]**'):
            c1, c2 = st.columns([1, 2])
            with c1:
                st.write('Tìm $m \\in \\mathbb{R}$ để hệ PT vô nghiệm')
                st.write('$\\qquad \\qquad \\begin{cases} m x_1 + x_2 + x_3 = 1 \\\\ x_1 + m x_2 + x_3 = m \\\\ x_1 + x_2 + mx_3 = m^2 \\end{cases}$')

        with st.expander('**:green[Câu 6]**'):
            a, b = st.columns([2, 3], gap='medium')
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
            c1, c2 = st.columns([1.21, 2.44], gap='large')
            with c1:
                st.write('Let $A$ be a 3x3 matrix such that')
                st.latex(r"B = \lim_{n \to \infty} A^n")
                st.write(r"exists. How many **different values** can the **`trace(B)` have for various $A$**")
                options = [r"A. None because $B$ cannot exist", "B. 1", "C. 2", "D. 3", "E. 4", "F. Uncountable infinte", "G. Countably infinte"]
                columns = st.columns([4, 3])
                for idx, res in enumerate(options):
                    col = columns[idx % 2]
                    with col:
                        st.write(res)
                _, c, _ = st.columns([1, 2, 1], gap='medium')
                with c:
                    trig_key = f"see_answer_{level}_{topic}_1"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                if see_answer:
                    cleft, _, cright, _ = st.columns([3.5, 0.2, 3, 0.1])
                    with cleft:
                        st.write("**:green[SOLUTION]**")
                        st.write(r"- Since $A$ is a square matrix, hence there exist a `diagonal matrix` $D$ and an `orthogonal matrix` $Q$ such that")
                        st.latex(r" A \, = \, Q D Q^T \; \Leftrightarrow \; A^n \, = \, Q D^n Q^T ")
                        st.write(r"So, if $\displaystyle \lim_{n \to \infty} A^n$ exists, then $\displaystyle \lim_{n \to \infty} D^n$ must be existed.")
                        st.write(r"- Without loss of generality, assume that")
                        st.latex(r" D = \left[ \begin{array}{c} d_1 & 0 & 0 \\ 0 & d_2 & 0 \\ 0 & 0 & d_3 \end{array} \right] ")
                        st.write(r"then $\displaystyle \lim_{n \to \infty} D^n$ exists **iff** all the `enginvalues` $d_1, d_2, d_3 \in [0, 1]$, and hence")
                        st.latex(r" \text{trace}\left( A^n \right) = d_1^n + d_2^n + d_3^n \quad \forall \; n ")
                    with cright:
                        st.write(r"""
                                Now, we will have 4 cases of these all `enginvalues`:
                                - Case 1: All of them is equal to 1, then 
                                
                                $\qquad \quad \qquad \text{trace}(B) = d_1 + d_2 + d_3 = 3$
                                - Case 2: All of them is less than $1$, then 

                                $\qquad \quad \text{trace}(B) \displaystyle = \lim_{n \to \infty} \left( d_1^n + d_2^n + d_3^n \right) = 0$
                                - Case 3. One of them is equal to 1, the others less than 1,

                                $\qquad \qquad \qquad \quad \text{trace}(B) = 1$

                                - Case 4. One of them less than 1,

                                $\qquad \qquad \qquad \quad \text{trace}(B) = 2$

                                Therefore, for various $A$, then $\text{trace}B$ only takes at most $4$ differents values be 
                                
                                $\qquad \qquad \qquad \quad \quad \lbrace 0,1,2,3 \rbrace$
                                """)

        with st.expander('**:green[Câu 2]**'):
            c1, c2 = st.columns([1.21, 4.11], gap='large')
            with c1:
                st.write(r''' 
                            Consider 
                            - a full-rank matrix $A$ of size $n \times m$ and 
                            - a vector $b \in \mathbb{R}^m$

                            When $m < n$, find 
                            
                            $\qquad \qquad \qquad x \in \mathbb{R}^n$ 
                            
                            with the smallest $2$-norm that solves 
                            
                            $\qquad \qquad \quad Ax \; = \; b$
                        ''')

        with st.expander('**:green[Câu 3]**'):
            c1, c2 = st.columns([1.21, 4.1], gap='large')
            with c1:
                st.write(r''' 
                            Consider 
                            - a full-rank matrix $A$ of size $n \times m$ and
                            - a vector $b \in \mathbb{R}^m$

                            When $m > n$, find 
                            
                            $\qquad \qquad \qquad x \in \mathbb{R}^n$ 
                            
                            that minimizes 
                            
                            $\qquad \qquad \quad \; \Vert Ax - b \Vert^2$
                        ''')

    elif level == 'Khó':
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns([2, 3])
            with c1:
                st.write('Cho $n \\in \\mathbb{N}$, tính định thức của ma trận sau')        
                st.write('$\\qquad \\qquad \\left. \\left[ \\begin{array}{ccccc} 1 & 2 & 3 & \\ldots & n \\\\ n & 1 & 2 & \\ldots & n - 1 \\\\ n-1 & n & 1 & \\ldots & n-2 \\\\ \\vdots & \\vdots & \\vdots & \\ddots & \\vdots \\\\ 2 & 3 & 4 & \\ldots & 1 \\end{array} \\right. \\right]$')

        with st.expander('**:green[Câu 2]**'):
            c1, c2 = st.columns([2, 3])
            with c1:
                st.write('Cho $n \\in \\mathbb{N}$, tính định thức của ma trận sau')        
                st.write('$\\qquad \\qquad \\left. \\left[ \\begin{array}{lllll} 1 & C_1^n & C_2^n & \\ldots & C_{n-1}^n \\\\ C_{n-1}^n & 1 & C_1^n & \\ldots & C_{n-2}^n \\\\ C_2^n & C_1^n & 1 & \\ldots & C_{n-3}^n \\\\ \\vdots & \\vdots & \\vdots & \\ddots & \\vdots \\\\ C_{n-1}^n & C_{n-2}^n & C_{n-3}^n & \\ldots & 1 \\end{array} \\right. \\right]$')

        with st.expander('**:green[Câu 3]**'):
            c1, c2 = st.columns([2, 3])
            with c1:
                st.write('Cho $n \\in \\mathbb{N}$, tính định thức của ma trận sau')        
                st.write('$\\qquad \\qquad \\left. \\left[ \\begin{array}{ccccc} 0 & 1 & 2 & \\ldots & n-1 \\\\ 1 & 0 & 1 & \\ldots & n - 2 \\\\ 2 & 1 & 0 & \\ldots & n-3 \\\\ \\vdots & \\vdots & \\vdots & \\ddots & \\vdots \\\\ n-1 & n-2 & n-3 & \\ldots & 0 \\end{array} \\right. \\right]$')

elif topic == "Brainteaster":
    if level == "Dễ":
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns([1.2, 3], gap='medium')
            with c1:
                st.write('''
                        - Initially, there are $500$ kilograms of tomatoes. 
                        - By mass, the tomatoes are $99 \\%$ liquid and $1 \\%$ solid. 
                        - Then, some liquid evaporates, and the tomatoes are now $98 \\%$ liquid and $2 \\%$ solid. 
                        
                        How many kilograms evaporated?
                    ''')
                trig_key = f"see_answer_{level}_{topic}_1"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    st.write("**:green[Solution]**")
                    st.write("Xem hình minh họa bên cạnh để nắm rõ hơn")
                    with c2:
                        cleft, cright = st.columns([2, 3], gap='medium')
                        img_path = Path(__file__).parent / "assets" / "br_logical/easy" / f"pic_01.png"
                        with cleft:
                            if img_path.exists():
                                st.write('')
                                st.image(img_path)
                        with cright:
                            st.write('')
                            st.write(r'''
                                        - Ban đầu, phần chất rắn [solid] chiếm $1$ \% tức là $5$ kg
                                        - Sau khi bay hơi (evaporation), $5$ kg khối lượng chất rắn này vẫn không đổi nhưng lúc này nó 
                                        chỉ còn chiếm $2$ \%
                                        - Do đó, tổng khối lượng còn lại (sau khi bay hơi) sẽ là: $\dfrac{5}{0.02} = 250$ kg                       
                                    ''')
                            st.write('Do đó, :green[khối lượng đã bay hơi]')
                            st.latex('\\boxed{500 - 250 = 250 \\; \\text{kg} }')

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
            st.write('--------')
            cleft, cmid, cright = st.columns([2, 2.5, 4], gap='medium')
            with cleft:
                trig_key = f"see_answer_{level}_{topic}_3"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    st.write('**:green[SOLUTION]**')
                    st.write('Claim cần phủ định có dạng:')
                    st.write('$\\qquad \\qquad \\boxed{\\exists n \\; \\forall m \\; P(n,m)}$')
                    with cmid:
                        st.write('')
                        st.write('')
                        st.write('')
                        st.write('''
                                    Nhắc lại các quy tắc phủ định lượng từ:
                                    - $\\neg(\\exists x \\; Q(x)) \\equiv \\forall x \\; \\neg Q(x)$
                                    - $\\neg(\\forall x \\; Q(x)) \\equiv \\exists x \\; \\neg Q(x)$
                                ''')
                    with cright:
                        st.write('Do đó phủ định của mệnh đề đã cho tức là:')
                        st.latex(''' 
                                    \\begin{align*}
                                        \\neg \\bigl( \\exists n \\; \\forall m \\; P(n,m) \\bigr)
                                        &\\equiv \\forall n \\; \\neg \\bigl( \\forall m \\; P(n,m) \\bigr) \\
                                        &\\equiv \\forall n \\; \\exists m \\; \\neg P(n,m)
                                    \\end{align*}
                                ''')
                        st.success('Như vậy đáp án đúng sẽ là $D$')

        with st.expander('**:green[Câu 4]**'):
            c1, c2 = st.columns([1.21, 2.44], gap='large')
            with c1:
                st.markdown('''
                                - The population of a desolate, remote planet is kept alive by a life support system.  
                                - The population **:blue[quadruples]** every $54$ years.  
                                - The life support system's capacity can only be **:orange[doubled]** every $54$ years.  

                                $\\qquad \\diamond$ Initial population: **2** people  
                                $\\qquad \\diamond$ Initial capacity: **16384** people  

                                **Question:** In how many years will the population outgrow the life support system?
                            ''')
                trig_key = f"see_answer_{level}_{topic}_4"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                
                if see_answer:
                    with c2:
                        st.write('''
                                    **:green[SOLUTION]**

                                    Let $t$ be the number of $54$-year periods. Then
                                    - Population: $P(t) = 2 \\times 4^t = 2^{2t+1}$
                                    - Capacity: $\\quad C(t) = 16384 \\times 2^t = 2^{t+14}$
                                    
                                    We need the smallest integer $t$ such that $P(t) > C(t)$:
                                ''')
                        st.latex('2^{2t+1} \\; > \\; 2^{t+14} \\qquad \\Rightarrow \\quad t > 13 \\qquad \\qquad (t \\in \\mathbb{Z})')
                        st.success('Therefore the smallest integer is $t = 14$ and the number of years is: $\\boxed{54 \\times 14 = 756}$')

        with st.expander('**:green[Câu 5]**'):
            st.write("If $|a - M| \\leq c$, and $|b - M| \\leq d$, which of the following statements is sufficient to imply that $|a - b| < e$?")
            c1, c2, c3, c4 = st.columns(4)
            with c1: st.write("A. |c - d| < e")
            with c2: st.write("B. |c - d| <= e") 
            with c3: st.write("C. c + d < e")
            with c4: st.write("D. Either d < c + e or c < d + e")
            trig_key = f"see_answer_{level}_{topic}_5"
            cleft, cright = st.columns([5, 6], gap='medium')
            with cleft:
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    st.write('**:green[SOLUTION]**')
                    st.write("- :green[The final answer is $C. \\; \\boxed{c + d \\, < \\, e}$], now we will go step by step.")
                    st.write("- Firstly, we have")
                    st.latex("|a - b| \\leq |a - M| + |b - M| \\leq c + d ")
                    st.write("- Next, to guarantee that $|a - b| < e$ then $c + d < e$. Hence $C$ is the correct answer.") 
                    with cright:
                        st.write(' ')
                        st.write(' ')
                        st.write("- Consider some counterexamples: Let $\\color{Red} \\boxed{c = 10, \\, d = 9, \\, e = 2}$ satisfied all these assumptions; we have:") 
                        st.latex("c + d = 19 \\qquad , \\qquad c - d = 1 \\leq e")
                        st.write("also")
                        st.latex("c < d + e \\qquad , \\qquad d < c + e")
                        st.write("but $c + d > e$")

        with st.expander('**:green[Câu 6]**'):
            st.write("Seven people are in an argument, but potentially some or all of them are :orange[liars]. They give the following statements:")
            c1,c2,c3 = st.columns([2,3,2])
            with c1: 
                st.write("- **Bob**: *'No one lies'*. <br><li> **Jennifer**: *'No one tells the truth.'* <br><li> **Conrad**: *'Jennifer is not a liar'*.", unsafe_allow_html=True)
            with c2: 
                st.write("- **Tom**: *'Conrad and Sherry always lie at the same time.'* <br><li> **Sherry**: *'Danny never lies.'*", unsafe_allow_html=True)
            with c3: 
                st.write("- **Danny**: *'Sherry is a liar.'* <br><li> **Adam**: *'Danny sometimes lies.'*", unsafe_allow_html=True)

            trig_key = f"see_answer_{level}_{topic}_6"
            cleft, cmid, cright = st.columns([3, 3.25, 4], gap='medium')
            with cleft:
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    st.write('**:green[SOLUTION]**')
                    st.write("""
                                - Clearly, **:violet[Jenifer's statement]** was **:red[wrong]** at first. If she tell a fact then 
                                this **:orange[contracdict]** to the fact she is :green[not lying]. Hence, **Jenifer** must be :red[lying]!
                                - Since **Jennifer** :red[lies], then **:violet[Bob]**'s claim is **:red[False]**; hence he 
                                will be also a :red[liar].
                                - Then, **:violet[Conrad]** is a :red[liar] because he stated that :orange[Jenifer is not a liar].

                                *Now, we can make sure that **:violet[Jenifer, Conrad]** and **:violet[Bob]** are these first $3$ :red[liars]*.
                            """)
                    with cmid:
                        st.write('')
                        st.write('')
                        st.write("""
                                    Next, consider **Sherry** and **Danny** (these two contradict each other). Either **Sherry** tells the truth and **Danny lies** or vice versa.
                                    - **Case A:** If **Sherry** is :green[truthful] → *Danny :blue[never lies]*. 
                                    But, **Danny** said: :orange[Sherry is a liar] which would be **:red[False]** → *:red[Danny is lying]*. 
                                    **:orange[Contradiction]**! Danny can't :blue[never lie] but :red[lie] now. Hence **:red[this case (case A) is impossible]**.
                                    - **Case B:** If **Sherry** is :red[lying] then her statement is :red[False] and *:blue[Danny sometimes lies]*. 
                                    So **Sherry** is :red[lying] and **:blue[Danny]** is telling the :blue[truth].

                                    *Now, we have one more :red[liar] here, **:violet[Sherry]**.*
                                """)
                    with cright:
                        st.write('')
                        st.write('')
                        st.write("""
                                    Finally, double check on **Tom** and **Adam**
                                    - If Danny never lies (contradicted by Sherry's false claim), then Adam is lying. 
                                    But now Sherry is lying about Danny :blue[never lies], which means Danny sometimes could lie or not. 
                                    But if Danny never lies, then Sherry's statement is true. This is a **contradiction**.
                                    - So Adam's statement :blue[Danny sometimes lies] aligns with Sherry's claim being false (Danny doesn't always tell the truth). Danny sometimes lies → meaning it is possible Danny lies in some cases, but here he is truthful.
                                    - Since both **Conrad** and **Sherry** are telling lies, so **Tom** tells the truth.
                                """)
                        st.success("Therefore, there are 4 liars (except for Tom, Danny and Adam)")

        with st.expander('**:green[Câu 7]**'):
            c1, c2 = st.columns([1, 2.44], gap='medium')
            with c1:
                st.write(''' 
                            Cho khối rubic $4 \\times 4 \\times 4$ tạo bởi các khối nhỏ $1 \\times 1 \\times 1$.
                            
                            Nếu ta sơn mặt ngoài của khối rubic, thì có bao nhiêu khối nhỏ $1 \\times 1 \\times 1$ sẽ có ít nhất một mặt được sơn?
                        ''')
                trig_key = f"see_answer_{level}_{topic}_7"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    st.write('**:green[SOLUTION]**')
                    st.write('$\\quad$ Thay vì cố gắng đếm có bao nhiêu khối $1 \\times 1 \\times 1$ được sơn, ta sẽ đếm **:blue[những khối không được sơn]**.')                
                    with c2:
                        cleft, cright, _ = st.columns([3, 4, 0.2], gap='medium')
                        with cleft:
                            img_path = Path(__file__).parent / "assets" / "br_logical/easy" / f"pic_07.png"
                            if img_path.exists():
                                st.image(img_path)                            
                        with cright:
                            st.write('- Một cách tổng quát, với khối lập phương cạnh $n$ với $n > 3$ thì luôn có phần lõi là khối')
                            st.write('$\\qquad \\qquad \\qquad \\quad \\quad (n-2) \\times (n-2) \\times (n-2)$')
                            st.write('$\\quad$ sẽ không được sơn bất cứ mặt nào')
                            st.write('- Ở đây với $n=4$ thì ta sẽ có $(n-2)^3 = 8$ khối con (với kích thước $1 \\times 1 \\times 1$) không được sơn')
                            st.write('- Suy ra, số khối được sơn ít nhất một mặt sẽ là')
                            st.write('$\\qquad \\qquad \\qquad \\qquad \\qquad \\boxed{4^3 - 8 = 56 \\text{ (khối) } }$')

        with st.expander('**:green[Câu 8]**'):
            c1, c2 = st.columns([0.8, 2.88], gap='medium')
            with c1:
                st.write('''
                            One hundred tigers and one sheep are put on a magic island that only has grass. 

                            Tigers can eat grass, but they would rather eat sheep. 

                            - **:blue[Assume A]**. Each time only one tiger can eat one sheep, and that tiger itself will become a sheep 
                            after it eats the sheep. 
                            - **:blue[Assume B]**. All tigers are smart and perfectly rational and they want to survive. 
                            
                            So will the sheep be eaten?
                    ''')
                trig_key = f"see_answer_{level}_{topic}_8"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    with c2:
                        cleft, cright = st.columns([5, 3], gap='medium')
                        with cleft:
                            st.write('''
                                        **:green[SOLUTION]**

                                        Ta bắt đầu từ những con số bé hơn để suy luận:
                                        
                                        $\\diamond$ Nếu chỉ có $1$ con hổ, chắc chắn nó sẽ ăn con cừu vì nó không cần lo bị con hổ khác ăn lại.
                                        
                                        $\\diamond$ Nếu có $2$ con hổ? 
                                        - Cả $2$ (con hổ) đều hoàn toàn đủ khôn ngoan để hiểu "chuyện gì xảy ra nếu nó ăn cừu"! 
                                        - :orange[Nó sẽ nghĩ: “Nếu ta ăn con cừu, ta sẽ biến thành cừu, rồi sẽ bị con hổ còn lại ăn.”] 
                                        - Vì vậy, để đảm bảo khả năng sống sót cao nhất, :blue[không con hổ nào chịu ăn cừu].

                                        $\\diamond$ Nếu có $3$ con hổ, con cừu sẽ bị ăn,
                                        - Mỗi con hổ đều nhận ra rằng một khi nó biến thành cừu thì chỉ còn lại $2$ con hổ,
                                        - Theo lập luận trên thì nó sẽ không bị ăn. :red[Do đó, con hổ nào nghĩ ra điều này 
                                        trước sẽ ăn cừu].
                                    ''')
                        with cright:
                            st.write('')
                            st.write(''' 
                                    $\\diamond$ Nếu có $4$ con hổ, mỗi con hổ đều hiểu rằng nếu nó ăn cừu thì nó sẽ biến thành cừu. 
                                    - Khi đó còn lại $3$ con hổ, nên nó sẽ bị ăn. 
                                    - Vì vậy, để đảm bảo khả năng sống sót cao nhất, :blue[không con hổ nào chịu ăn cừu].

                                    Theo đúng logic này, ta có thể chứng minh một cách tự nhiên rằng:
                                    
                                    $\\quad \\vdash$ Nếu số lượng hổ là chẵn thì con cừu không bị ăn.
                                    
                                    $\\quad \\therefore$ Nếu số lượng hổ là lẻ thì con cừu sẽ bị ăn.
                                    
                                       $ \\quad $ 

                                    Với trường hợp $n = 100$ (chẵn), con cừu sẽ không bị ăn.
                                ''')


        with st.expander('**:green[Câu 9]**'):
            c1, c2 = st.columns([1, 2.44], gap='medium')
            with c1:
                st.write('''
                            An ant wants to get from one corner of a cube of volume $1 \\; m^3$ to the opposite corner.

                            How far will the ant travel if it takes the shortest distance?
                        ''')
                trig_key = f"see_answer_{level}_{topic}_9"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    with c2:
                        cleft, cright = st.columns([3, 5], gap='medium')
                        with cleft:
                            img_path = Path(__file__).parent / "assets" / "br_logical/easy" / f"pic_09.png"
                            if img_path.exists():
                                st.image(img_path)
                            
                        with cright:
                            st.write('''
                                        **:green[SOLUTION]**

                                        The key to this problem is **unfold the cube**. Then the problem is the same as asking the distance to go from one corner of a rectangle
                                        of size $1 \\times 2$ to the oposite corner.

                                        Hence,
                                        
                                        $\\qquad \\qquad \\sqrt{1^2 + 2^2} = \\sqrt{5}$

                                        is the shortest distance.
                                    ''')

        with st.expander('**:green[Câu 10]**'):
            c1, c2 = st.columns([1.21, 4.11], gap='large')
            with c1:
                st.write('''
                            - Suppose there are $9$ marbles in a jar, one heavier than the rest.
                            - You have a set of scales and weights of as many as you want a maximumn of $3$ times to ascertain which marble is the heaviest.

                            How do you archive this?
                        ''')
                _, c, _ = st.columns([1,2,1])
                with c:
                    trig_key = f"see_answer_{level}_{topic}_10"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                if see_answer:
                    cleft, _, cright, _ = st.columns([2.5, 0.2, 2, 0.1])
                    with cleft:
                        st.write("**:green[SOLUTION]**")
                        st.write("We have a balance scale, so each weighing has three possible outcomes: left side heavier, right side heavier, or both sides equal.")
                        img_path = Path(__file__).parent / "assets" / "br_logical/easy" / f"pic_10.png"
                        if img_path.exists():
                            st.image(img_path)
                        st.write("This lets us gain information about three groups at once.")
                    with cright:
                        st.write("""
                                    **:blue[Strategy]**

                                    **:blue[Step 1. Divide the 9 marbles into three groups of 3]**. Weigh Group A (3 marbles) against Group B (3 marbles).
                                    - If they balance → the heavy marble is in the untouched Group C.
                                    - If they do not balance → the heavy marble is in the heavier of the two groups just weighed.

                                    In either case we now have a group of only 3 candidate marbles, and we still have two weighings left.

                                    **:blue[Step 2. Take the 3 remaining candidates]**. Weigh two of them against each other.
                                    - If one side is heavier → that marble is the heaviest.
                                    - If they balance → the third (unweighed) marble is the heaviest.

                                    We are done in at most 2 weighings (well within the allowed maximum of 3).
                                """)

        with st.expander('**:green[Câu 11]**'):
            c1, c2 = st.columns([1, 2.88], gap='large')
            with c1:
                st.write('''
                            There are $n$ lions in a cage. 
                            - A piece of meat is thrown into the cage. 
                            - A lion can either eat the whole piece of meat or none of it.
                            - If it eats the meat, it falls asleep and becomes to the other lions a piece of meat.

                            What happens?
                        ''')
                _, c, _ = st.columns([1,2,1])
                with c:
                    trig_key = f"see_answer_{level}_{topic}_11"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                if see_answer:
                    cleft, _, cright, _ = st.columns([1.2, 0.2, 2, 0.1])
                    with cleft:
                        st.write("**:green[SOLUTION]**")
                        st.write("We solve the problem by induction on the number of lions $n$")
                        img_path = Path(__file__).parent / "assets" / "br_logical/easy" / f"pic_11.png"
                        if img_path.exists():
                            st.image(img_path)
                    with cright:
                        st.write("""
                                    **:blue[Base cases]**:

                                    - $n = 0$: Nothing happens.
                                    - $n = 1$: The single lion eats the meat.
                                    - $n = 2$: Neither lion eats. If one eats, it falls asleep and becomes meat for the remaining lion, 
                                    who will then eat it. Since every lion prefers to stay alive, neither eats.

                                    **:blue[Inductive step]:**

                                    Assume the statement is true for all numbers of lions less than $k$.
                                    - If $k$ is odd: The lion that is in the best position to eat knows that after it eats, there will 
                                    be $k-1$ (even) lions left. By the inductive hypothesis, those $k-1$ lions will not eat. Therefore, 
                                    it is safe to eat, and the closest lion eats the meat.
                                    - If $k$ is even: The lion that would eat knows that after it eats there will be $k-1$ (odd) lions left. 
                                    By the inductive hypothesis, one of those remaining lions will eat it. Therefore no lion dares to eat.

                                    **:red[Conclusion]**:
                                    - When $n$ is odd, the meat is eaten.
                                    - When $n$ is even, no lion eats the meat.                                    
                                """)

    elif level == 'Trung bình':
        with st.expander('**:green[Câu 1]**'):
            st.write('How many times a day do the :green[hour] and :red[minute hands] of an :blue[analog clock] form a :orange[right angle]?')
            trig_key = f"see_answer_{level}_{topic}_1"
            see_answer = st.button("Xem lời giải", key=hash(trig_key))

            if see_answer:
                cleft, cright = st.columns([2, 3.2], gap='medium')
                with cleft:
                    st.write(r"""
                                Consider the `angular velocity` from `00:00` to `23:59`, we have 
                                - For `minute hands`, $6$ `degress` per minute ($360^{\circ}$ for only `60 minutes`)
                                - For `hour hands`, $0.5$ `degrees` per minute (`12 hours` x `60 minutes` for $360^{\circ}$)
                            """)
                    
                    img_path = Path(__file__).parent / "assets" / "br_logical/medium" / f"pic_01.png"
                    if img_path.exists():
                        st.image(img_path)

                with cright:
                    st.write('So, we need to find')
                    st.write(r'$\qquad \qquad \qquad \left[ \begin{array}{c} \; \vert 6 t - 0.5 t \vert &=& \dfrac{\pi}{2} + 2k\pi \\ \\ \; \vert 6 t - 0.5 t \vert &=& \dfrac{3\pi}{2} + 2k\pi \end{array} \right. \quad , \qquad k \in \mathbb{Z}, \quad t \in \left[ \underset{00:00}{\underbrace{0}} \; , \; \underset{23:59}{\underbrace{1439}} \right]$')
                    st.write(r"""
                                where $t$ is the `timestamp in minutes` from `00:00` to `23:59`. 
                                
                                Now, convert the `left-hand-side` to `radian`, we have

                                $\qquad \qquad \qquad \qquad \qquad \vert 6 \, t - 0.5 \, t \vert \; = \; \left| (5.5) \cdot \dfrac{\pi}{180} \right| \cdot t \; = \; \dfrac{11 \pi }{360} \cdot t$

                                Therefore, the `equation` becomes
                            """)
                    st.write(r"$\qquad \qquad \qquad \left[ \begin{array}{ccl} t &=& \dfrac{180 + 720 k}{11} \qquad [ \; 22 \text{ solutions } ] \\ \\ t &=& \dfrac{540 + 720 k}{11} \qquad [ \; 22 \text{ solutions } ] \end{array} \right. \qquad , \; k \in \mathbb{Z}, \quad t \in [0, 1439]$")
                    st.success(r"Hence, the number of times formed a right angle is $44$.")

        with st.expander('**:green[Câu 2]**'):
            c1, c2 = st.columns([2, 7], gap='large')
            with c1:
                st.write("""
                            If 
                            - **WHITE = 000**, 
                            - :red[**RED** = 101], 
                            - :blue[**BLUE** = 110], and 
                            - :violet[**PURPLE** = 100], 
                        
                            then what three-digit string corresponds to **:yellow[YELLOW]**?
                        """)
                trig_key = f"see_answer_{level}_{topic}_2"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    with c2:
                        st.write('**:green[SOLUTION]**')
                        cleft, cright = st.columns([3.5, 2], gap='medium')
                        with cleft:
                            st.write(r"- We know that :violet[PURPLE] is combined between :red[RED] and :blue[BLUE], then which operator $F$ will be satisfied this?")
                            st.write(r"$\qquad \qquad \qquad \qquad \text{AND}(110, 101) = 100 \quad \text{XNOR}(110, 101) = 100$")
                            st.write("By the logical operations above, then we have **AND** vs **XNOR**. So next we must select which one is valid based on the assumption **WHITE** *is combined by 3 basic colors :red[RED], :green[GREEN], :blue[BLUE]*, now we must find :green[GREEN] ")
                            st.write(r"- Fisrtly, suppose that $F$ is **AND** operator, and GREEN = $xyz$, then ")
                            st.write(r"$\qquad \qquad \qquad 000 = \text{AND}( 101, 110, xyz ) \Rightarrow \; xyz \in \lbrace 011, 010, 001 \rbrace$")
                        with cright:
                            st.write("So we will skip this case")
                            st.write(r"- Next, suppose that $F$ is *XNOR* operator, and GREEN = $xyz$, then ")
                            st.write(r"$\qquad \qquad 000 = \text{XNOR}( 101, 110, xyz )$")
                            st.write(r'$\qquad \quad \Rightarrow \; xyz = 011$')
                            st.success("Hence, **YELLOW** is **XNOR(BLUE, GREEN) = 010**") 

        with st.expander('**:green[Câu 3]**'):
            c1, c2 = st.columns([1.21, 3.2], gap='large')
            with c1:
                st.write('''
                            Four people, $A$, $B$, $C$ and $D$ need to get across a river. 
                            - The only way to cross the river is by an old bridge, which holds at most 2 people at a time. 
                            - Being dark, they can't cross the bridge without a torch, of which they only have one. So each pair can only walk at the
                            speed of the slower person. 
                            - They need to get all of them across to the other side as quickly as possible. 
                            - $A$ is the slowest and takes 10 minutes to cross; $B$ takes 5 minutes; $C$ takes 2 minutes; and $D$ takes 1 minute.
                            
                            What is the minimum time to get all of them across to the other side?
                        ''')
                _, c, _ = st.columns([1, 2, 1])
                with c:
                    trig_key = f"see_answer_{level}_{topic}_3"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                if see_answer:
                    st.write("**:green[SOLUTION]**")
                    cleft, _, cright, _ = st.columns([3, 0.2, 1.8, 0.1])
                    with cleft:
                        st.write("The key point is to realize that the $10$-minute person should go with the $5$-minute person.")
                        img_path = Path(__file__).parent / "assets" / "br_logical/medium" / f"pic_03.png"
                        if img_path.exists():
                            st.image(img_path)          
                    with cright:
                        st.write("""
                                    And this should not happen in the first crossing, otherwise one of them
                                    have to go back.

                                    So 
                                    - $C$ and $D$ should go across first ($2$ min); then 
                                    - send $D$ back ($1$ min); 
                                    - $A$ and $B$ go across ($10$ min); 
                                    - send $C$ back ($2$ min); 
                                    - $C$ and $D$ go across again (2 min).

                                    It takes $17$ minutes in total. 
                                    
                                    Alternatively, we can 
                                    - send $C$ back first and then 
                                    - $D$ back in the 2nd round, 
                                    
                                    which takes 17 minutes as well.
                                """)

    elif level == 'Khó':
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns([1, 3], gap='medium')
            with c1:
                st.write("""
                            A sultan has captured 50 wise men. He has a glass currently standing bottom down. 
                            - Every minute he calls one of the wise men who can choose either to turn it over (set it upside down or bottom down) or to do nothing. 
                            - The wise men will be called randomly, possibly for an infinite number of times. 
                            
                            When someone called to the sultan correctly states that all wise men have already been called to the sultan at least once, everyone goes free. 
                            - But if his statement is wrong, the sultan puts everyone to death. 
                            - The wise men are allowed to communicate only once before they get imprisoned into separate rooms (one per room)

                            Design a strategy that lets the wise men go free.
                        """, unsafe_allow_html=True)
                trig_key = f"see_answer_{level}_{topic}_1"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    with c2:
                        st.write('**:green[SOLUTION]**')
                        cleft, cright = st.columns([7, 9], gap='medium')
                        with cleft:
                            st.write("""
                                        For the strategy to work, one wise man, let's call him the **spokesman**, will state that *everyone has been called*. 
                                        
                                        Then, what does that tell us?
                                        - 1. All the other 49 wise men are equivalent (symmetric)
                                        - 2. The spokesman will be different
                                    """)
                            img_path = Path(__file__).parent / "assets" / "br_logical/hard" / f"pic_01.png"
                            if img_path.exists():
                                st.image(img_path)

                        with cright:
                            st.write("So naturally those 49 equivalent wise men SHOULD act in the same way and the spokesman SHOULD act differently")
                            st.success(r"""
                                            And here is our strategies:
                                            
                                            $\diamond$ Everyone of 49 wisemen                            
                                            - **SHOULD flip** the glass **upside down** the **first time** that he sees the glass `bottom down`                          
                                            - and DO-NOTHING if the glass is already `upside down` or he has flipped the glass once.
                                            
                                            $\diamond$ The spokesman 
                                            - **SHOULD flip** the glass **bottom down** each time he sees tha glass `upside down`
                                            - and **DO NOTHING** if the glass is already `bottom-down`
                                            
                                            After he does the $49^{\text{th}}$ flip, that meant all 49 wisemen have been called, then he can declare that all the wiseman have been called
                                        """)

elif topic == 'Dãy & chuỗi số':
    if level == 'Dễ':
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns([1, 3], gap='medium')
            with c1:
                st.write('Tìm một dãy Cauchy nhưng không hội tụ')

                trig_key = f"see_answer_{level}_{topic}_1"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    st.write("""
                                **:green[SOLUTION]**

                                Đầu tiên, ta sẽ nhắc lại các khái niệm :blue[dãy hội tụ] và :blue[dãy Cauchy]
                            """)
                    with c2:
                        cleft, cright = st.columns([3, 3.6], gap='medium')
                        with cleft:
                            st.write(''' 
                                        **Reminder 1. :blue[dãy $(x_n) \\subset X$ hội tụ về $x_0 \\in X$]** nếu và chỉ nếu

                                        $\\quad \\forall \\epsilon > 0, \\; \\exists n_{\\epsilon} \\in \\mathbb{N}$ s.t 
                                        $\\; d(x_n, x_0) < \\epsilon, \\qquad \\forall n \\geq n_{\\epsilon} $

                                        **Reminder 2. :blue[dãy $(x_n) \\subset X$ Cauchy trên $X$]** nếu và chỉ nếu

                                        $\\quad \\forall \\epsilon > 0, \\; \\exists n_{\\epsilon} \\in \\mathbb{N}$ s.t 
                                        $\\; d(x_n, x_m) < \\epsilon, \\quad \\forall n, m \\geq n_{\\epsilon} $

                                        :red[Xét dãy] $\\color{red} x_n = \\tfrac{1}{n}$ :red[trên] $\\color{red} X = (0, 1]$ với metric 
                                        
                                        $\\qquad \\qquad \\qquad \\qquad \\quad d(x, y) = |x-y|$
                                    ''')
                        with cright:
                            st.write('''
                                        Khi đó,
                                        - rõ ràng $0 < x_n \\leq 1$ nên $(x_n) \\subset X$
                                        - Giả sử $n,m \\geq N$. Không mất tính tổng quát, giả sử $n \\geq m$, khi đó: 
                                        
                                        $\\qquad d(x_n, x_m) = \\dfrac{|n-m|}{nm} < \\dfrac{1}{m} < \\dfrac{1}{N} < \\epsilon \\quad \\forall n, m > n_{\\epsilon} $
                                        - $x_n$ hội tụ về $0$ nhưng $0 \\not \\in X$, 
                                        
                                        do đó không hội tụ trong nửa khoảng $(0, 1]$
                                    ''')

        with st.expander('**:green[Câu 2]**'):
            c1, c2 = st.columns([1.2, 3], gap='medium')
            with c1:
                st.write('Tìm một dãy bị chặn nhưng không phải Cauchy')

                trig_key = f"see_answer_{level}_{topic}_2"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    st.write("**:green[SOLUTION]**")
                    st.write('Ở câu trước, ta đã nhắc lại định nghĩa dãy bị chặn và dãy Cauchy, bây giờ ta sẽ là định nghĩa của :blue[dãy bị chặn]')
                    with c2:
                        cleft, cright = st.columns([3, 3.6], gap='medium')
                        with cleft:
                            st.write('''
                                        **Reminder 1. :blue[dãy $(x_n) \\subset X$ bị chặn ]** nếu và chỉ nếu

                                        $\\qquad \\exists r > 0$ s.t $|x_n| \\leq r, \\; \\forall n \\in \\mathbb{N}$

                                        :red[Lúc này, ta xét dãy] 
                                        
                                        $\\qquad \\qquad \\color{red} x_n = (-1)^n$ 
                                        
                                        trên metric space $(\\mathbb{R}, |\\cdot|)$
                                    ''')
                        with cright:
                            st.write('''
                                        Khi đó, 
                                        - rõ ràng $|x_n| = 1$ nên $(x_n)$ bị chặn
                                        - Lấy $\\epsilon = 1,$ khi đó $\\forall N_{\\epsilon} \\in \\mathbb{N}$, 
                                        ta chọn $\\begin{cases} n = N_{\\epsilon} + 1 \\\\ m = N_{\\epsilon} + 2 \\end{cases}$

                                        $\\qquad d(x_n, x_m) = |(-1)^n - (-1)^m| = 2 \\not < \\epsilon$
                                        - Do đó $(x_n)$ không phải là dãy Cauchy
                                    ''')

        with st.expander('**:green[Câu 3]**'):
            c1, c2 = st.columns([1.2, 3], gap='medium')
            with c1:
                st.write('Xác định tính hội tụ của chuỗi sau:')
                st.write('$\\qquad \\qquad \\quad \\displaystyle \\sum_{n=1}^{\\infty} n^{-2} \\sin \\dfrac{(2n - 1) \\pi}{2^n}$')
                trig_key = f"see_answer_{level}_{topic}_3"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    st.write('Khi bàn về sự hội tụ của chuỗi số (khác với dãy số), ta sẽ dùng một số tiêu chuẩn hội tụ như :blue[tiêu chuẩn so sánh], :blue[tiêu chuẩn tỉ số], và :blue[chuỗi điều hòa], etc.')
                    with c2:
                        cleft, cright = st.columns([3, 3.6], gap='medium')
                        with cleft:
                            st.write('- Đầu tiên, ta đặt')
                            st.write('$\\qquad \\qquad  \\color{red} \\begin{cases} a_n = n^{-2} \\sin \\dfrac{(2n - 1) \\pi}{2^n} \\\\ b_n = n^{-2} \\end{cases}$')
                            st.write('- Theo :blue[$p$-series] thì chuỗi $\\sum_{n \\geq 1} n^{-p}$ hội tụ khi & chỉ khi')
                            st.write(r'$\qquad \qquad \qquad \qquad p \; > \; 1$')
                            st.write('$\\quad$ Do đó $\\sum b_n$ là chuỗi hội tụ')
                        with cright:
                            st.write('- Tiếp theo, bằng tiêu chuẩn so sánh, ta có')
                            st.write('$\\qquad \\diamond \\quad \\dfrac{(2n-1)}{2^n} \\in (0, 1)$ nên $\\sum a_n$ là chuỗi số dương')
                            st.write('$\\qquad \\diamond \\quad a_n \\leq b_n$ bởi $\\sin \\left( \\dfrac{(2n-1) \\pi}{2^n} \\right) \\leq 1$')
                            st.write('$\\qquad \\diamond \\quad \\sum b_n$ là chuỗi hội tụ')
                            st.write('Như vậy, $\\sum a_n$ cũng là chuỗi hội tụ.')

        with st.expander('**:green[Câu 4]**'):
            c1, c2 = st.columns([1.25, 3], gap='medium')
            with c1:
                st.write('Xác định tính hội tụ của chuỗi sau:')
                st.write('$\\qquad \\qquad \\displaystyle \\sum_{n=1}^{\\infty} \\dfrac{1}{\\sqrt{n + \\sqrt{n^2 - 1}}}$')
                st.write('và tính tổng chuỗi (nếu có).')
                trig_key = f"see_answer_{level}_{topic}_4"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    st.write('- Đầu tiên, ta thấy rằng bậc tối đã trong mẫu thức của chuỗi là $1/2$, nên ta sẽ dùng tiêu chuẩn so sánh dạng tỷ số để chứng minh chuỗi này phân kỳ.')
                    with c2:
                        cleft, cright = st.columns([3, 3.6], gap='medium')
                        with cleft:
                            st.write('- Đặt')
                            st.write('$\\qquad \\quad  \\begin{cases} a_n = \\left( n + \\sqrt{n^2 - 1} \\right)^{-1/2} \\\\ b_n \\, = \\; n^{-1/2} \\end{cases}$')
                            st.write('$\\quad$ Ta xét')
                            st.write('$\\qquad \\qquad \\dfrac{a_n}{b_n} = \\sqrt{ \\dfrac{n}{n + \\sqrt{n^2 - 1}} }$')
                            st.write('- Dễ thấy rằng')
                            st.write('$\\qquad \\qquad \\displaystyle \\lim_{n \\to \\infty} \\dfrac{a_n}{b_n} \\in (0, \\infty)$')
                        with cright:
                            st.write('Thật vậy,')
                            st.write('$\\qquad \\qquad \\displaystyle \\lim_{n \\to \\infty} \\dfrac{a_n}{b_n} = \\lim_{n \\to \\infty} \\sqrt{ \\dfrac{1}{1 + \\sqrt{1 - 1/n^2}} } = \\dfrac{1}{\\sqrt{2}}$')
                            st.write('và $\\alpha = \\displaystyle \\lim_{n \\to \\infty} \\dfrac{a_n}{b_n} \\in (0, \\infty)$')
                            st.write('- Vì $\\sum b_n$ là chuỗi phân kỳ, nên $\\sum a_n$ cũng là chuỗi phân kỳ (theo tiêu chuẩn so sánh dạng tỷ số).')

    elif level == 'Trung bình':
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns([1.25, 3])
            with c1:
                st.write('Xác định tính hội tụ của chuỗi sau:')
                st.write('$\\qquad \\qquad \\displaystyle \\sum_{n=1}^{\\infty} n^{-1} \\sin \\dfrac{(2n+1) \\pi}{2}$')
                trig_key = f"see_answer_{level}_{topic}_1"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    st.write('Đặt $a_n = n^{-1}$, mà chuỗi này có chứa đại lượng $\\sin \\left( \\tfrac{(2n+1) \\pi}{2} \\right)$ nên đây là **:orange[chuỗi đan dấu]**.')
                    with c2:
                        cleft, cright = st.columns([3, 3.6], gap='medium')
                        with cleft:
                            st.write('')
                            st.write('Dễ dàng nhận thấy rằng')
                            st.write('$\\qquad \\qquad \\sin \\dfrac{(2n+1) \\pi}{2} = (-1)^n$')
                            st.write('Do đó, ta có thể viết lại chuỗi như sau:')
                            st.write('$\\qquad \\qquad \\displaystyle \\color{red} \\sum_{n=1}^{\\infty} n^{-1} \\sin \\dfrac{(2n+1) \\pi}{2} = \\sum_{n=1}^{\\infty} \\dfrac{(-1)^n}{n}$')
                        with cright:
                            st.write('')
                            st.write('Mặt khác, theo **:blue[tiêu chuẩn Lebnizt]**, ta có')
                            st.write('- $a_n$ là dãy giảm dần, vì $a_n > a_{n+1} \\qquad \\forall n \\in \\mathbb{N}$')
                            st.write('- $a_n \\to 0$ khi $n \\to \\infty$')
                            st.write('Do đó, chuỗi $\\displaystyle \\sum_{n=1}^{\\infty} \\dfrac{(-1)^n}{n}$ hội tụ.')

        with st.expander('**:green[Câu 2]**'):
            c1, c2 = st.columns([1.1, 4.11], gap='medium')
            with c1:
                st.write('Xác định tính hội tụ của chuỗi sau:')
                st.write('$\\qquad \\qquad \\; \\displaystyle \\sum_{n=1}^{\\infty} \\dfrac{2^{-n}}{n(n + 1)}$')
                st.write('và tính tổng chuỗi (nếu có).')
                _, c, _ = st.columns([1, 2.88, 1.21])
                with c:
                    trig_key = f"see_answer_{level}_{topic}_2"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                if see_answer:
                    cleft, cright = st.columns([1.1, 2], gap='medium')
                    with cleft:
                        st.write("**:green[SOLUTION]**")
                        st.write("- CM hội tụ. Đặt")
                        st.write(r"$\qquad \qquad a_n \; = \; \dfrac{2^{-n}}{n \, (n+1)} \;$ và $\; b_n = n^{-2}$")
                        st.write(r'''
                                    Khi đó: 
                                    - $\sum b_n$ là chuỗi hội tụ (theo :blue[$p$-series])
                                    - $a_n \leq b_n, \quad \forall n \geq 1$
                                ''')
                        st.write(r'Như vậy chuỗi $\sum a_n$ hội tụ (theo :red[tiêu chuẩn so sánh])')
                        st.write('- Tiếp theo, ta sẽ CMR')
                        st.write(r"$\qquad \qquad \quad \displaystyle \sum_{n=1}^{\infty} \dfrac{2^{-n}}{n(n + 1)} \; = \; 1 - \ln 2$")
                    with cright:
                        st.write(r'Thật vậy, theo công thức logarithm, ta có:')
                        st.write(r"$\qquad \qquad \qquad \qquad \qquad \displaystyle \sum_{n=1}^{\infty}\frac{x^n}{n} \; = \; -\ln(1-x), \quad \forall |x|<1.$")
                        st.write('Hơn nữa,')
                        st.write(r"$\qquad \begin{array}{rcl} \displaystyle \sum_{n=1}^{\infty} \, \dfrac{2^{-n}}{n \, (n+1)} \; = \; \sum_{n=1}^{\infty} \, 2^{-n} \left( \dfrac{1}{n} - \dfrac{1}{n+1} \right) &=& \displaystyle \sum_{n=1}^{\infty}\frac{(1/2)^n}{n} \, - \, \sum_{n=1}^{\infty}\frac{(1/2)^n}{n+1} \\[12pt] &=& \displaystyle \sum_{n=1}^{\infty}\frac{(1/2)^n}{n} \, - \, 2\cdot \sum_{n=1}^{\infty}\frac{(1/2)^{n+1}}{n+1} \\[12pt] &=& \displaystyle \sum_{n=1}^{\infty}\frac{(1/2)^n}{n} \, - \, 2\cdot \sum_{n=2}^{\infty}\frac{(1/2)^{n}}{n} \\[12pt] &=& -\ln(1-\tfrac{1}{2}) - 2\left(-\ln \left(1- \tfrac{1}{2} \right)- \tfrac{1}{2} \right) \\[6pt] & = & \quad \boxed{1 - \ln 2} \end{array}$")

        with st.expander('**:green[Câu 3]**'):
            c1, c2 = st.columns([1.21, 4.11], gap='medium')
            with c1:
                st.write('Cho $\\theta \\in \\mathbb{R}$; xác định tính hội tụ của chuỗi sau và tính tổng chuỗi (nếu có):')
                st.write('$\\qquad \\qquad \\displaystyle \\sum_{n=0}^{\\infty} \\dfrac{\\cos n \\theta}{n !}$')

    elif level == 'Khó':
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns([1, 3])
            with c1:
                st.write('Tính')
                st.write('$\\qquad \\qquad \\quad \\displaystyle \\sum_{i=1}^{\\infty} \\dfrac{1}{n^2}$')

        with st.expander('**:green[Câu 2]**'):
            c1, c2 = st.columns([1, 3])
            with c1:
                st.write('Tính')
                st.write('$\\qquad \\qquad \\quad \\displaystyle \\sum_{i=1}^{\\infty} \\dfrac{(-1)^{n+1}}{n^2}$')

        with st.expander('**:green[Câu 3]**'):
            c1, c2 = st.columns([1, 3])
            with c1:
                st.write('Cho $|z| \\, < \\, 1$, CMR')
                st.write('$\\qquad \\displaystyle \\ln (1 + z) \\, = \\, \\sum_{i=1}^{\\infty} \\dfrac{(-1)^{n-1} z^n}{n}$')

    elif level == 'Cực khó':
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns([1, 3])
            with c1:
                st.write('Cho')
                st.write('$\\qquad \\qquad f_n(x) \\, = \\, \\cos (\\pi x)^{2n}$')
                st.write('tính')
                st.write('$\\qquad \\qquad \\qquad \\displaystyle \\lim_{n \\to \\infty} f_n(x)$')

        with st.expander('**:green[Câu 2]**'):
            c1, c2 = st.columns([1, 3])
            with c1:
                st.write('Cho')
                st.write('$\\qquad f_n(x) \\, = \\, nx (1 - x)^n \\quad x \\in [0, 1]$')
                st.write('tính')
                st.write('$\\qquad \\qquad \\qquad \\displaystyle \\lim_{n \\to \\infty} f_n(x)$')

        with st.expander('**:green[Câu 3]**'):
            c1, c2 = st.columns([1, 3])
            with c1:
                st.write('Cho')
                st.write('$\\qquad \\qquad f_n(x) \\, = \\, \\dfrac{x}{1 + n x^2}$')
                st.write('tính')
                st.write('$\\qquad \\qquad \\qquad \\displaystyle \\lim_{n \\to \\infty} f_n(x)$')

elif topic == 'ODE & PDE':
    if level == 'Dễ':
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns([1, 6], gap='large')
            with c1:
                st.write("Giải PTVP sau:")
                st.write("$\\qquad y^{'} = x y$")
                trig_key = f"see_answer_{level}_{topic}_1"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    with c2:
                        cleft, cright = st.columns([1, 2], gap='medium')
                        with cleft:
                            st.write('**:green[SOLUTION]**')
                            st.write('Ta có')
                            st.write('$\\qquad \\quad \\dfrac{dy}{dx} = x y \\; \\Rightarrow \\; \\dfrac{dy}{y} = x dx$')
                        with cright:
                            st.write('Lấy tích phân $2$ vế, ta được')
                            st.write('$\\qquad \\qquad \\begin{array}{rccl} & \\ln y &=& \\dfrac{x^2}{2} + C \\\\ \\\\ \\Rightarrow & y &=& K \\cdot \\exp \\left( \\tfrac{x^2}{2} \\right) \\end{array}$')

        with st.expander('**:green[Câu 2]**'):
            c1, c2 = st.columns([1, 6], gap='large')
            with c1:
                st.write("Giải PTVP sau:")
                st.write("$\\qquad \\dfrac{dy}{dx} = \\dfrac{xy}{y^2 + 1}$")
                trig_key = f"see_answer_{level}_{topic}_2"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    with c2:
                        cleft, cright = st.columns([1.2, 2], gap='medium')
                        with cleft:
                            st.write('**:green[SOLUTION]**')
                            st.write('Ta có')
                            st.write('$\\qquad \\quad x \\, dx \\; = \\; \\dfrac{(y^2 + 1)}{y} \\, dy \\; = \\; \\left( y + \\dfrac{1}{y} \\right) dy$')
                        with cright:
                            st.write('Lấy tích phân $2$ vế')
                            st.write('$\\qquad \\qquad \\dfrac{1}{2} x^2 = \\dfrac{1}{2} y^2 + \\ln y + C$')
                            st.write('Do đó,')
                            st.write("$\\qquad \\qquad x = \\pm \\sqrt{y^2 + 2 \\ln y + K }$")

        with st.expander('**:green[Câu 3]**'):
            c1, c2 = st.columns([1.21, 2.88], gap='small')
            with c1:
                c1l, c1r = st.columns(2)
                with c1l:
                    st.write("Giải PTVP sau:")
                    st.write("$\\qquad \\begin{cases} u_t + 3 u_x = 1 \\\\ \\quad u(x, 0) = x^2 \\end{cases}$")
                with c1r:
                    st.write('')
                    st.write('')
                    trig_key = f"see_answer_{level}_{topic}_3"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    st.write('**:blue[Reminder]**')
                    st.write('Một cách tổng quát với phương trình có dạng')
                    st.write(r'$\qquad u_t + a u_x = f(x,t), \qquad u(x,0)=\varphi(x)$')
                    st.write('có **:red[nghiệm tổng quát]**:')
                    st.write(r'$\displaystyle \color{Red} \boxed{u(x,t)=\varphi(x-at)+\int_0^t f\bigl(x-a(t-s),s\bigr)\,\mathrm{d}s}$')
                    with c2:
                        cleft, cright = st.columns([1.2, 2], gap='medium')
                        with cleft:
                            st.write('**:green[SOLUTION]**')
                            st.write('Trở lại bài toán, thay:')
                            st.write(r'$\qquad \quad \quad a=3 \, , \; f\equiv 1 \, , \; \varphi(x)=x^2$')
                            st.write('ta được')
                            st.write(r'$\qquad \begin{array}{rcl} u(x,t) &=& \displaystyle (x-3t)^2+\int_0^t 1 \, \mathrm{d}s \\[9pt] &=& \; \color{Blue} \boxed{(x \, - \, 3t)^2 \; + \; t} \end{array}$')
                        with cright:
                            st.write('Để chứng minh dạng nghiệm tổng quát này, ta sẽ dùng phương pháp đặc trưng:')
                            st.write(r'$\qquad \qquad \qquad \qquad \dfrac{\mathrm{d}x}{\mathrm{d}t}=a \quad\Rightarrow\quad x-at=\xi=\text{const}.$')
                            st.write('Do đó,')
                            st.write(r'$\qquad \qquad \qquad \qquad \qquad \dfrac{\mathrm{d}}{\mathrm{d}t}u(\xi+at,t)=f(\xi+at,t)$')
                            st.write(r'Lấy tích phân từ $0$ đến $t$:')
                            st.write(r'$\qquad \qquad \qquad \quad \displaystyle u(\xi+at,t) \; = \; \varphi(\xi)+\int_0^t f(\xi+as,s)\,\mathrm{d}s.$')
                            st.write(r'Thay $\xi=x-at$ vào công thức trên, ta được :red[nghiệm tổng quát] cần tìm.')

        with st.expander('**:green[Câu 4. linear homogeneous 2nd-order DE with constant coef]**'):
            c1, c2 = st.columns([0.88, 4.11], gap='small')
            with c1:
                st.write("Giải PTVP sau:")
                st.write(r"$\qquad \quad f'' - 2 f' - 3 f \, = \, 0$")
                st.write("biết rằng")
                st.write(r"$\qquad \qquad \begin{cases} \, f(0) \, = \; 5 \\[6pt] \, f'(0) \, = \, -1 \end{cases}$")
                trig_key = f"see_answer_{level}_{topic}_4"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    with c2:
                        cleft, cright = st.columns([3.4, 2])
                        with cleft:
                            st.write("**:blue[Reminder (linear homogeneous second-order differential equation with constant coefficient)]**")
                            st.write('Còn được biết đến với cách dịch phương trình vi phân (PTVP) tuyến tính thuần nhất với hệ số hằng')
                            st.write('Dạng tổng quát của bài toán này:')
                            st.write(r"$\qquad \qquad \qquad \qquad \qquad A f''(x) \, + \, B f'(x) \, + \, C f(x) \; = \; 0$")
                            st.write(r'với $A, B, C$ là các hệ số hằng; thì ta sẽ dùng **phương pháp đặc trưng** $f(x) = \alpha e^{r x}$ để đưa nó về dạng')
                            st.write(r'$\qquad \qquad \qquad \qquad \qquad \qquad A r^2 \, + \, B r \, + \, C \; = \; 0$')
                            st.write(r'Nghiệm thuần nhất của PT trên sẽ được biện luận theo tam thức bậc hai $\Delta \, = \, B^2 - 4 AC$')
                            st.write(r"""
                                        Theo đó
                                        - Nếu $\Delta > 0$ thì ứng với $2$ nghiệm phân biệt $r_1, r_2$ nên $f(x)$ có dạng 
                                        
                                        $\qquad \qquad \qquad \qquad \qquad \qquad \qquad \color{green} \boxed{\alpha_1 e^{r_1 x} + \alpha_2 e^{r_2 x}}$
                                        - Nếu $\Delta = 0$ thì phương trình có nghiệm kép và $f(x)$ có dạng 
                                        
                                        $\qquad \qquad \qquad \qquad \qquad \qquad \qquad \color{blue} \boxed{\left(\alpha_1 x + \alpha_2 \right) \cdot e^{r_0 x}}$
                                        - Nếu $\Delta < 0$ thì ta có nghiệm phức $r_1 \pm r_2 i$ nên $f(x)$ có dạng 
                                        
                                        $\qquad \qquad \qquad \qquad \qquad \quad \color{red} \boxed{e^{r_1 x} \cdot \left(\alpha_1 \cos (r_2 x) + \alpha_2 \sin (r_2 x) \right)}$
                                    """)
                        with cright:
                            st.write('**:green[SOLUTION]**')
                            st.write(r'$\;$ Trở lại bài toán này với')
                            st.write(r'$\qquad \qquad \quad A = 1, \; B = -2, \; C = -3$')
                            st.write(r'$\qquad \qquad \Rightarrow \; \Delta \, = \, B^2 - 4 AC \, = \, 16 \; > \; 0$')
                            st.write('suy ra nghiệm đặc trưng của phương trình:')
                            st.write(r'$\qquad \quad r^2 - 2 r - 3 \; = \; 0 \quad \Rightarrow \quad \begin{cases} r_1 = 3 \\[3pt] r_2 = -1 \end{cases}$')
                            st.write('Do đó, nghiệm thuần nhất có dạng')
                            st.write(r'$\qquad \qquad \qquad f(x) \; = \; \alpha_1 e^{3x} \, + \, \alpha_2 e^{-x}$')
                            st.write('Ngoài ra,')
                            st.write(r"$\qquad \begin{cases} f(0) = 5 \\[3pt] f'(0) = -1 \end{cases} \quad \Rightarrow \quad \begin{cases} \alpha_1 + \alpha_2 = 5 \\[5pt] 3 \alpha_1 - \alpha_2 = -1 \end{cases}$")
                            st.write(r'Cuối cùng, ta được $\alpha_1 = 1 \;$ và $\; \alpha_2 = 4$, hay')
                            st.write(r'$\qquad \qquad \qquad \boxed{f(x) \, = \, e^{3x} + 4e^{-x}}$')

        with st.expander('**:green[Câu 5 (Slope of tangent line)]**'):
            c1, c2 = st.columns([0.92, 2.88], gap='small')
            with c1:
                st.write("Find the **:red[slope]** at $(2, 1)$ of the equation")
                st.write(r"$\qquad \qquad 2xy^2 \, + \, 2 xy \, + \, x^2 y \; = \; 12$")
                _, c, _ = st.columns([1, 2, 1])
                with c:
                    trig_key = f"see_answer_{level}_{topic}_5"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    with c2:
                        cleft, cright = st.columns([1.2, 1.9], gap='large')
                        with cleft:
                            st.write('**:blue[Reminder]**')
                            st.write(r'The **:red[slope of the tangent line]** to the implicit curve $\color{red} F(x,y)=0$ at $\color{red} (x_0,y_0)$ is given by:')
                            st.write(r'$\qquad \qquad \qquad \color{red} \dfrac{dy}{dx} = -\dfrac{F_x(x_0,y_0)}{F_y(x_0,y_0)}$')
                            st.write('where $F_x, F_y$ denote the partial derivatives of $F$ with respect to $x, y$ respectively')
                            st.write(r'$\qquad \qquad \quad F_x = \dfrac{\partial F}{\partial x} \,$ and $\; F_y = \dfrac{\partial F}{\partial y}$')
                            st.write(r':red[Noting that $(x_0, y_0)$ must be satisfied $F(x_0, y_0) \; = \; 0$]')
                        with cright:
                            st.write('**:green[SOLUTION]**')
                            st.write('Back to this problem, let')
                            st.write(r'$\qquad \qquad \qquad \qquad \qquad F(x, y) = 2xy^2 \, + \, 2 xy \, + \, x^2 y \, - \, 12$')
                            st.write(r'This is easy to verify that $\color{Green} F(2, 1) = 0$. Moreover')
                            st.write(r'$\qquad \qquad \qquad \begin{cases} F_x = 2y^2+2y+2xy \\ F_y = 4xy+2x+x^2 \end{cases} \quad \Rightarrow \quad \begin{cases} F_x(x,y) = 2y^2 + 2y + 2xy \\ F_y(x,y) = 4xy + 2x + x^2 \end{cases}$')
                            st.write('Therefore, the slope of $F(x, y)$ at $(2, 1)$ is ')
                            st.write(r'$\qquad \qquad \qquad \qquad \qquad \qquad \boxed{- \frac{F_x(2,1)}{F_y(2,1)} \; = \; \dfrac{-1}{2}}$')

        with st.expander('**:green[Câu 6 (Integrating factor method)]**'):
            c1, c2 = st.columns([0.8, 2.88], gap='small')
            with c1:
                st.write("Giải PTVP sau")
                st.write(r"$\qquad \qquad y' \, + \, 2xy \; = \; e^{x - x^2}$")
                st.write('với')
                st.write(r'$\qquad \qquad \quad y(0) \; = \, -1$')
                _, c, _ = st.columns([0.8, 2, 1])
                with c:
                    trig_key = f"see_answer_{level}_{topic}_6"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                cleft, cmid, cright = st.columns([5.2, 5, 5], gap='medium')
                with cleft:
                    st.write('**:blue[Reminder (phương pháp thừa số tích phân)]**')
                    st.write('Dạng tổng quát:')
                    st.write(r'$\qquad \quad \dfrac{dy}{dx} \, + \, P(x) \, y \; = \; Q(x), \quad P(x) \neq 0$')
                    st.write('Ta sẽ nhân $2$ vế với')
                    st.write(r'$\qquad \qquad \mu(x) \, = \, \displaystyle \exp\left( \int P(x) dx \right)$')
                with cmid:
                    st.write('Đặt')
                    st.write(r'$\qquad \qquad v(x) \, = \, \mu(x) \cdot y(x)$')
                    st.write('ta được')
                    st.write(r"$\qquad \quad v'(x) \, = \, P(x) \, y \, + \, y' \, \mu(x)$")
                    st.write('suy ra')
                    st.write(r"$\qquad \begin{cases} \displaystyle v(x) \, = \, \int \mu(x) Q(x) dx \, + \, C \\[9pt] \, y \, = \, \displaystyle \dfrac{1}{\mu(x)} \left( \int \mu(x) Q(x) dx \, + \, C \right) \end{cases}$")
                with cright:
                    st.write('**:green[SOLUTION]**')
                    st.write('Trở lại bài toán với')
                    st.write(r'$\qquad \quad P(x) = 2x, \; Q(x) = e^{x - x^2}$')
                    st.write(r'ta được $\mu(x) \, = \, e^{x^2}$ và')
                    st.write(r'$\qquad \qquad y \; = \; e^{-x^2} \, \left( e^{x} + C \right)$')
                    st.write(r'Thay vào $y(0) = -1$, ta được $C = -2 \,$ và')
                    st.write(r'$\qquad \quad \; \boxed{y \; = \; e^{-x^2} \, \left( e^{x} \, - \, 2 \right)}$')

    elif level == 'Trung bình':
        with st.expander('**:green[Câu 1. non-linear homogeneous 2nd-order DE with constant coef]**'):
            c1, c2 = st.columns([1, 4], gap='small')
            with c1:
                st.write("Giải PTVP sau:")
                st.write("$\\qquad f^{''} - 2 f^{'} + f = \\sin x$")
                st.write("biết rằng $f(0) = 0$ và $f'(0) = 2$")
                _, c, _ = st.columns([0.8, 2, 1])
                with c:
                    trig_key = f"see_answer_{level}_{topic}_1"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    with c2:
                        cleft, cright = st.columns([5, 6], gap='medium')
                        with cleft:
                            st.write('**:blue[Reminder]**')
                            st.write('Đối với PTVP bậc $2$ dạng **:red[không thuần nhất]** với hệ số hằng')
                            st.write(r"$\qquad \quad \quad A f''(x) + B f'(x) + C f(x) = \varphi(x)$")
                            st.write('thì ngoại trừ :blue[nghiệm đặc trưng (NĐT)] :orange[[xem Câu 4 - level Easy]], ta cần xác định thêm :blue[nghiệm riêng] khi vế phải có dạng:')
                            st.write(r'$\qquad \varphi(x) = e^{\alpha x} \cdot [ P_1(x) \cos \beta x + P_2(x) \sin \beta x]$')
                        with cright:
                            st.write(r'''
                                        và ta có cần lưu ý trường hợp sau:
                                        - nếu $\alpha + \beta i$ **:red[không phải NĐT]** của phương trình đặc trưng thì nghiệm riêng

                                        $\qquad \qquad f_p(x) = e^{\alpha x} \cdot \left[ Q_1(x) \cos \beta x + Q_2(x) \sin \beta x \right]$
                                        - nếu $\alpha + \beta i$ **:red[là NĐT]** từ phương trình đặc trưng thì nghiệm riêng

                                        $\qquad \qquad f_p(x) = x e^{\alpha x} \cdot \left[ Q_1(x) \cos \beta x + Q_2(x) \sin \beta x \right]$

                                        trong đó $P_1, Q_1$ và $P_2, Q_2$ là các đa thức có cùng bậc.
                                    ''')
                        st.write("**:green[SOLUTION]**")
                        sol_left, sol_right = st.columns([2.44, 2.88], gap='medium')
                        with sol_left:
                            st.write(r"""
                                        Trở lại bài toán, dễ dàng tìm được NĐT của phương trình này có dạng:

                                        $\qquad \qquad \qquad \quad f_c (x) \, = \, ( c_1 x + c_2 ) e^x $

                                        Hơn nữa, với $\varphi(x) = \sin x$ nên bằng đồng nhất thức, ta được

                                        $\qquad \qquad \qquad \alpha = 0, \; P_1(x) = 0, \; Q_1(x) = 1$

                                        do đó $\alpha$ không là nghiệm của PTĐT nên nghiệm riêng sẽ có dạng

                                        $\qquad \qquad \qquad \; f_p(x) \, = \, \lambda_2 \sin x + \lambda_2 \cos x$

                                        Giải phương trình

                                        $\qquad \qquad f_p'' - 2f_p' + f_p \, = \, \sin x \quad \Rightarrow \quad \begin{cases} \lambda_1 = 0 \\[4pt] \lambda_2 = \tfrac{1}{2} \end{cases}$
                                    """)
                        with sol_right:
                            st.write('Lúc này, nghiệm tổng quát có dạng:')
                            st.write(r'$\qquad \qquad \qquad f(x) \, = \, f_c(x) + f_p(x) \, = \, \left( c_1 x + c_2 \right) e^x + \dfrac{1}{2} \cos x$')
                            st.write('Kết hợp với cặp điều kiện đầu')
                            st.write(r"$\qquad \qquad \qquad \qquad \quad \begin{cases} f'(0) = 0 \\[6pt] f''(0) = 2 \end{cases} \quad \Rightarrow \quad \begin{cases} c_1 = \dfrac{5}{2} \\[4pt] c_2 = \dfrac{-1}{2} \end{cases}$")
                            st.write('Do đó')
                            st.latex(r'\boxed{f(x) = \dfrac12(5x-1)e^x + \dfrac12\cos x}')

        with st.expander('**:green[Câu 2]**'):
            c1, c2 = st.columns([1.21, 4.11], gap='small')
            with c1:
                st.write("Giải PTVP sau:")
                st.write(r"$\qquad \qquad y^{'''} - 3 y^{''} - y^{'} + 3 y \; = \; 0$")
                st.write('với điều kiện')
                st.write(r"$\qquad \qquad \quad \begin{cases} y(0) \, = \, 0 \\[4pt] y'(0) \, = \, 0 \\[4pt] y''(0) = -8 \end{cases}$")
                _, c, _ = st.columns([0.8, 2, 1])
                with c:
                    trig_key = f"see_answer_{level}_{topic}_2"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    with c2:
                        cleft, _, cright = st.columns([1, 0.21, 2.2], gap='small')
                        with cleft:
                            st.write('**:green[SOLUTION]**')
                            st.write(r'Đây tiếp tục là dạng **:orange[PTVP bậc 3 thuần nhất với hệ số hằng]**, nên ta sẽ tiếp tục sử dụng phương pháp đặc trưng $\color{Blue} y = c \cdot e^{r x}$ để đưa về PTĐT:')
                            st.write(r'$\qquad \qquad \quad \boxed{r^3 - 3r^2 - r + 3 = 0}$')
                            st.write('và ta dễ dàng tìm được các nghiệm đơn là')
                            st.write(r'$\qquad \qquad \; r_1 = 1, \; r_2 = -1, \; r_3 = 3$')
                        with cright:
                            st.write('do đó, nghiệm đặc trưng có dạng')
                            st.write(r'$\qquad \qquad \qquad \qquad \qquad y \; = \; c_1 \, e^{x} + c_2 \, e^{-x} + c_3 \, e^{3x}$')
                            st.write('Kết hợp với điều kiện đầu tại $x=0$, ta được hệ')
                            st.write(r'$\qquad \qquad \qquad \begin{cases} \; c_1 + c_2 + c_3 \; = \; 0 \\[4pt] c_1 - c_2 + 3 \, c_3 \; = \; 0 \\[4pt] c_1 + c_2 + 9 \, c_3 \; = \, -8 \end{cases} \quad \Rightarrow \quad \begin{cases} c_1 \; = \; 2 \\[4pt] c_2 \, = -1 \\[4pt] c_3 \; = \; -1 \end{cases}$')
                            st.write(r'Do đó, nghiệm đặc trưng của PTVP đã cho là $\color{Green} \boxed{y \; = \; 2 \, e^{x} - e^{-x} - e^{3x}}$')

        with st.expander('**:green[Câu 3]**'):
            c1, c2 = st.columns([1, 4], gap='small')
            with c1:
                st.write("Giải PTVP sau:")
                st.write("$\\qquad \\begin{cases} u_t + 9 u_x \\, = \\, x \\\\ \\quad u(x, 0) = \\sin x \\end{cases}$")
                _, c, _ = st.columns([0.8, 2, 1])
                with c:
                    trig_key = f"see_answer_{level}_{topic}_3"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                if see_answer:
                    cleft, cright = st.columns([2.44, 2.88], gap='medium')
                    with cleft:
                        st.write('**:green[SOLUTION]**')
                        st.write('Bài toán (VTVP) này cùng dạng với **:blue[Câu 3 [level Easy - ODE & PDE]]**, thì nghiệm của bài toán có dạng:')
                        st.write(r'$\qquad \quad \displaystyle u(x,t) \; = \; \varphi(x-at)+\int_0^t f\bigl(x-a(t-s),s\bigr) \, ds$')
                        st.write('trong đó:')
                        st.write(r'$\qquad \qquad \qquad a = 9, \; f(x,t) = x, \; \varphi(x) = \sin x$')
                    with cright:
                        st.write('Ta có')
                        st.write(r'$\qquad \qquad f \bigl( x - 9(t-s), s \bigr) \, = \, x-9(t-s) \, = \, x-9t+9s$')
                        st.write(r'$\qquad \Rightarrow \displaystyle \int_0^t(x-9t+9s)\,ds \, = \, \Bigl[ (x-9t)s + \dfrac{9}{2} s^2\Bigr]_0^t \; = \; (x-9t)t+\dfrac{9}{2} t^2$')
                        st.write('Do đó')
                        st.write(r'$\qquad \qquad \qquad \qquad \qquad \boxed{u(x,t) \; = \; \sin(x-9t)+xt-\dfrac{9}{2} t^2}$')

    if level == 'Khó':
        with st.expander('**:green[Câu 1. PTVP Bernoulli]**'):
            c1, c2 = st.columns([0.89, 4.11], gap='small')
            with c1:
                st.write("Giải PTVP sau:")
                st.write(r"$\qquad y^{'} = 5y + e^{-2x} y^{-2}$")
                st.write("biết rằng")
                st.write(r'$\qquad \qquad y(0) = 2$')
                _, c, _ = st.columns([0.8, 2, 1])
                with c:
                    trig_key = f"see_answer_{level}_{topic}_1"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                if see_answer:
                    cleft, cright = st.columns([3, 4], gap='medium')
                    with cleft:
                        st.write('**:blue[Reminder]**')
                        st.write('PTVP Bernoulli nếu có dạng')
                        st.write(r"$\qquad \qquad \qquad y' \, + p(x) \cdot y \; = \; q(x) \cdot y^n, \quad n \in \mathbb{R}$")
                        st.write(r'Khi $n \neq 1$ thì ta sẽ nhân $2$ vế với $\color{Red} \boxed{(1- n)\, y^{-n}}$ để đưa nó về dạng')
                        st.write(r"$\qquad \quad \color{Red} (1-n) \,y' \cdot y^{-n} \; + \; (1-n) \, p(x) \cdot y^{1-n} \; = \; (1-n) \, q(x)$")
                        st.write('Khi đó, đặt')
                        st.write(r"$\qquad \quad \quad u \; = \; y^{1-n} \quad \Rightarrow \quad u' \; = \; (1-n) \, y^{-n} \, y'$")
                        st.write('Lúc này, PTVP đã cho sẽ trở thành dạng tuyến tính bậc nhất')
                        st.write(r"$\qquad \qquad \quad u' + (1-n) p(x) \, u \; = \; (1-n) q(x)$")
                        st.write('**:green[SOLUTION]**')
                        st.write('Trong bài toán này')
                        st.write(r'$\qquad \qquad \quad \quad n=-2, \; p(x) = -5, \; q(x) = e^{-2x}$')
                        st.write(r'Do đó, với $\color{Red} u = y^3$, PTVP trở thành:')
                        st.write(r"$\qquad \qquad \qquad \qquad \quad \color{Red} u' - \, 15u \; = \; 3e^{-2x} \;$")
                    with cright:
                        st.write(r'- Để tìm $u$, ta sẽ sử dụng **:blue[phương pháp thừa số tích phân (xem câu 6, level easy)]**.')
                        st.write(r'$\quad$ Theo đó, nhân $2$ vế với $\; \color{Red} e^{-15x}$, ta được')
                        st.write(r"$\qquad \qquad \qquad \qquad \qquad \quad \color{Red} e^{-15 x} \, u' \; - \; 15 \, e^{-15 x} \, u \quad = \quad 3 \, e^{-17 x}$")
                        st.write(r"- Lúc này, đặt $\; \color{Red} v(x) = e^{-15 x} \, u(x)$, ta được")
                        st.write(r"$\qquad \qquad \qquad \qquad \quad \color{Red} v'(x) \; = \; u'(x) \, e^{-15x} - 15e^{-15x} \, u(x) \; = \; 3 e^{-17 x}$")
                        st.write(r'$\quad$ Suy ra')
                        st.write(r"$\qquad \qquad \qquad \qquad \qquad \displaystyle v(x) = \int v'(x) dx \; = \; -\dfrac{3}{17} \, e^{-2 x} \, + \, C$")
                        st.write(r"$\qquad \qquad \qquad \qquad \Rightarrow \; \color{Red} \boxed{ u(x) = e^{15x} \cdot v(x) = \dfrac{-3}{17} e^{-2x} + C e^{15 x}}$")
                        st.write('- Như vậy,')
                        st.write(r"$\qquad \qquad \qquad \qquad \qquad y \; = \; \sqrt[3]{u (x)} \; = \; \sqrt[3]{\dfrac{-3}{17} e^{-2x} + C e^{15 x}}$")
                        st.write(r'$\quad$ Thay điều kiện $y(0)=2$ ta tìm được $C = \dfrac{139}{17}$ và do đó')
                        st.write(r"$\qquad \qquad \qquad \qquad \qquad \qquad \color{Red} \boxed{y \; = \; \sqrt[3]{\dfrac{139 \, e^{15x} \, - \, 3 e^{-2x}}{17}}}$")

        with st.expander('**:green[Câu 2 (công thức Liouville)]**'):
            c1, c2 = st.columns([1.21, 2.88], gap='medium')
            with c1:
                st.write("Tìm nghiệm tổng quát của:")
                st.write(r"$\qquad (1-x) \, y'' \; - \; x \, y' \; + \; y \; \; = \; \; 0$")
                _, c, _ = st.columns([0.8, 2, 1])
                with c:
                    trig_key = f"see_answer_{level}_{topic}_2"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                if see_answer:
                    with c1:
                        st.write('**:blue[Reminder (Ostrogradsky–Liouville)]**')
                        st.write('Mọi PTVP bậc $2$ thuần nhất có dạng')
                        st.write(r"$\qquad \qquad y'' \, + \, p(x) \, y' \, + \, q(x) y \; = \; 0$")
                        st.write('Nếu ta đã biết một nghiệm riêng $y_1$ thì nghiệm riêng còn lại (linear independent with $y_1$) sẽ được xác định bởi')
                        st.write(r'$\qquad \qquad y_2 = y_1 (x) \cdot \displaystyle \int \dfrac{\exp \left( - \int p(x) dx \right) }{y_1^2(x)} dx$')
                        st.write('và nghiệm bài toán là')
                        st.write(r'$\qquad \qquad \qquad y \, = \, C_1 y_1(x) + C_2 y_2(x)$')
                    cleft, cright = st.columns([7, 5], gap='medium')
                    with cleft:
                        st.write('**:green[SOLUTION]**')
                        st.write(r'- Đầu tiên, ta thấy rằng $\color{Red} y_1 = x$ là một nghiệm của PTVP này.')
                        st.write(r'$\quad$ Thật vậy')
                        st.write(r"$\qquad \quad \begin{cases} \, y_1' \; = \, 1 \\[4pt] y_1'' \, = \, 0 \end{cases} \quad \Rightarrow \quad \boxed{\begin{array}{rcl} \text{LHS} &=& (1-x) \, y_1'' \; - \; x \, y_1' \; + \; y_1 \\[4pt] & = & (1-x) \cdot 0 \, - \, x \cdot 1 \, + \, x \; = \; 0 \end{array}}$")
                        st.write('- Tiếp theo, ta sẽ dùng công thức hạ bậc để tìm nghiệm riêng thứ hai, ta sẽ chia cả $2$ vế cho $1-x$ trong PTVP ban đầu để đưa về dạng')
                        st.write(r"$\qquad \qquad \qquad \qquad \qquad \quad y'' \, + \, p(x) \, y' \, + \, q(x) y \; = \; 0$")
                        st.write(r'$\quad$ trong đó')
                        st.write(r'$\qquad \qquad \qquad \qquad \qquad p(x) \, = \, \dfrac{x}{1-x} , \; q(x) \, = \, \dfrac{1}{1 - x}$')
                        st.write(r'$\qquad$ với giả định $\boxed{x \neq 1}$')
                    with cright:
                        st.write('- Lúc này, theo công thức Liouville')
                        st.write(r'$\qquad \qquad \quad y_2 = x \cdot \displaystyle \int \dfrac{e^{-P(x)}}{x^2} dx$')
                        st.write(r'$\quad$ với')
                        st.write(r'$\qquad \quad P(x) \; = \; \displaystyle \int \dfrac{x}{1-x} dx \; = \; x + \ln |1-x|$')
                        st.write(r'$\qquad \Rightarrow \quad e^{-P(x)} \; = \; \dfrac{e^{-x}}{|1-x|}$')
                        st.write('- Do đó')
                        st.write(r'$\qquad \qquad y_2 = x \cdot \displaystyle \int \dfrac{e^{-x}}{x^2 |1 - x|}dx$')
                        st.write(r'$\quad$ nên nghiệm sẽ là')
                        st.write(r'$\qquad \quad \color{Red} \boxed{y = C_1 x + C_2 x \, \displaystyle \int \dfrac{e^{-x}}{x^2 |1 - x|}dx}$')

        with st.expander('**:green[Câu 3 (method of variation of parameters)]**'):
            c1, c2 = st.columns([1.21, 2.44], gap='medium')
            with c1:
                st.write("Giải PTVP sau:")
                st.write(r"$\qquad \qquad \qquad y'' - y \, = \, \dfrac{e^x}{e^x + 1}$")
                _, c, _ = st.columns([0.8, 2, 1])
                with c:
                    trig_key = f"see_answer_{level}_{topic}_3"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                if see_answer:
                    with c1:
                        st.write('**:blue[Reminder]**')
                        st.write('Giả sử PTVP bậc $2$ không thuần nhất với hệ số hằng,')
                        st.write(r"$\qquad \quad \qquad a \, y'' \; + \; b \, y' \; + \; c \, y \; = \; f(x)$")
                        st.write('có nghiệm đặc trưng')
                        st.write(r'$\qquad \qquad \quad y_c(x) \; = \; \alpha_1 \, y_1(x) + \alpha_2 \, y_2(x)$')
                        st.write('thì nghiệm riêng dưới dạng:')
                        st.write(r'$\qquad \displaystyle y_p = -y_1 \int \dfrac{y_2 f(x)}{W(y_1, y_2)} \, dx + y_2 \int \dfrac{y_1 f(x)}{W(y_1, y_2)} \, dx$')
                        st.write('trong đó,')
                        st.write(r"$\qquad \qquad W(y_1, y_2) \; = \; y_1 \, y_2' - y_2 \, y_1'$")
                    cleft, cright = st.columns([6, 5], gap='small')
                    with cleft:
                        st.write('**:green[SOLUTION]**')
                        st.write('Trở lại bài toán, PTĐT có dạng')
                        st.write(r'$\qquad \quad \qquad \qquad \quad r^2 - 1 = 0$')
                        st.write(r'có $2$ nghiệm phân biệt $r_1 = 1 \;$ và $\; r_2 = -1$, hay')
                        st.write(r'$\qquad \qquad y_1(x) = e^x, \;$ và $\; y_2(x) = e^{-x}$')
                        st.write('nên nghiệm đặc trưng có dạng')
                        st.write(r'$\qquad \quad \qquad y_c(x) \; = \; \alpha_1 \, e^{x} + \alpha_2 \, e^{-x}$')
                        st.write('Hơn nữa, hệ số Wronski:')
                        st.write(r'$\qquad \quad W(y_1, y_2) \; = \; e^x \cdot (-e^{-x}) \, - \, e^x \cdot e^{-x} = \; -2$')
                        st.write('suy ra')
                        st.write(r'$\qquad \begin{array}{rcl} \displaystyle \int \dfrac{y_2 f(x)}{W(y_1, y_2)} \, dx &=& \displaystyle \int \dfrac{1}{-2 \, (e^x + 1)} \, dx \\[9pt] &=& \dfrac{-1}{2} \displaystyle \int \left[ \dfrac{1}{e^x} - \dfrac{1}{e^x + 1} \right] \cdot e^x \, dx \\[8pt] &=& \dfrac{-1}{2} \, \ln \dfrac{e^x}{e^x + 1} \end{array}$')
                    with cright:
                        st.write('tương tự')
                        st.write(r'$\quad \begin{array}{rcl}  \displaystyle \int \dfrac{y_1 f(x)}{W(y_1, y_2)} \, dx &=& \dfrac{-1}{2} \displaystyle \int \left[ 1 - \dfrac{1}{e^x + 1} \right] \cdot e^x \, dx \\[9pt] &=& \dfrac{-1}{2} \left[ e^x - \ln (e^x + 1) \right] \end{array}$')
                        st.write('dẫn đến nghiệm tổng quát có dạng')
                        st.write(r'$\qquad \qquad \boxed{y(x) = \alpha_1 e^x \, + \, \alpha_2 e^{-x} \, + \, y_p(x)}$')
                        st.write('trong đó,')
                        st.write(r'$\qquad \quad y_p = \dfrac{e^{x}}{2} \, \ln \left( \dfrac{e^x}{e^x + 1} \right) \; - \; \dfrac{ 1 - e^{-x} \ln (e^x + 1) }{2}$')

elif topic == 'Vi Tích phân':
    if level == 'Dễ':
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns([1.21, 2], gap='medium')
            with c1:
                st.write('Tính')
                st.write('$\\qquad \\qquad \\displaystyle I \\, = \\, \\int_0^{\\pi / 2} \\left( x \\sin x + x^2 \\cos x \\right) dx$')
                trig_key = f"see_answer_{level}_{topic}_1"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    st.write('**:green[SOLUTION]**')
                    st.write('$\\quad$ Nhắc lại công thức của :blue[tích phân từng phần (integration by parts)]')
                    st.write('$\\qquad \\qquad \\displaystyle \\int_a^b u(x) dv \\, = \\, u(x) v(x) \\Big \\vert_a^b - \\int_a^b v(x) du$')
                    with c2:
                        st.write('')
                        st.write('''
                                    Ta có

                                    $\\qquad \\qquad \\displaystyle I_1 \\; = \\; \\int_0^{\\pi / 2} x \\sin x \\, dx \\, = \\; (-x \\cos x) \\Big \\vert_0^{\\pi/2} + \\int_0^{\\pi / 2} \\cos x \\, dx = 1$

                                    và

                                    $\\qquad \\qquad \\displaystyle I_2 \\; = \\; \\int_0^{\\pi / 2} x^2 \\cos x \\, dx \\, = \\; \\left( x^2 \\sin x \\right) \\Big \\vert_0^{\\pi/2} - 2 \\int_0^{\\pi/2} x \\sin x \\, dx \\; = \\; \\left( \\dfrac{\\pi}{2} \\right)^2 - 2 I_1 \\; = \\; \\dfrac{\\pi^2}{4} - 2$

                                    Vậy
                                    
                                    $\\qquad \\qquad \\qquad \\qquad \\displaystyle I \\; = \\; I_1 + I_2 \\; = \\; \\dfrac{\\pi^2}{4} - 1$
                                ''')

        with st.expander('**:green[Câu 2]**'):
            c1, c2 = st.columns([1.21, 2.44], gap='medium')
            with c1:
                st.write('Tính')
                st.write('$\\qquad \\qquad \\qquad  \\displaystyle \\dfrac{d}{dx} \\left( x^{x^x} \\right)$')
                trig_key = f"see_answer_{level}_{topic}_2"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    st.write('**:green[SOLUTION]**')
                    st.write('Nhắc lại công thức đạo hàm của hàm mũ:')
                    st.write("$\\qquad \\qquad \\color{Green} \\boxed{ \\dfrac{d}{dx} x^{u(x)} = x^{u(x) - 1} \\cdot \\left( u(x) + x \\cdot \\ln x \\cdot u^{'}(x) \\right)}$")

                    with c2:
                        st.write('')
                        st.write('''
                                    Thay $u(x) = x^x$, ta có

                                    $\\qquad \\qquad \\qquad \\qquad \\qquad \\qquad \\qquad \\qquad \\qquad u^{'}(x) \\; = \\; \\dfrac{d}{dx} \\left( x^x \\right) \\; = \\; x^{x} \\cdot \\left( \\ln x + 1 \\right)$

                                    Do đó,
                                ''')
                        st.latex(r'''
                                    \begin{align*}
                                    \dfrac{d}{dx}\left(x^{x^x}\right)
                                    & = & x^{x^x - 1}\Big(x^x + x\ln x\cdot x^x(\ln x + 1)\Big) \\[6pt]
                                    & = & x^{x^x - 1}\cdot x^x\Big(1 + x\ln x\,(\ln x + 1)\Big) \\[6pt]
                                    & = & \color{Blue} \boxed{ x^{x^x + x - 1}\Big(1 + x\ln x\,(1 + \ln x)\Big)}
                                    \end{align*}
                                ''')

        with st.expander("**:green[Câu 3 (King's property)]**"):
            c1, c2 = st.columns([1, 2.44], gap='medium')
            with c1:
                st.write('Tính')
                st.write('$\\qquad \\qquad \\displaystyle I \\; = \\; \\int_0^{\\pi / 4} \\log (1 + \\tan x) dx$')
                trig_key = f"see_answer_{level}_{topic}_3"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    st.write('**:green[SOLUTION]**')
                    st.write('''
                                Bài toán này sẽ trở nên đơn giản hơn nếu ta sử dụng **:blue[King's property]**.
                                Theo đó, với bất kỳ $f$ đối xứng trên $(a, b)$, tức là

                                $\\qquad \\qquad \\color{Red} f(x) = f(a+b-x) \\qquad \\forall x \\in (a, b)$ 

                                thì 

                                $\\qquad \\qquad \\color{Red} \\displaystyle \\int_a^b f(x) \\,dx \\; = \\; \\int_a^b f(a+b-x) \\,dx$

                                Trong bài toán này, 
                                
                                $\\qquad \\quad \\quad a=0$, $b=\\dfrac{\\pi}{4}$ và $f(x) = \\ln (1 + \\tan x)$
                            ''')
                    with c2:
                        cleft, cright = st.columns([6, 5], gap='medium')
                        with cleft:
                            st.write('')
                            st.write('')
                            st.write('')
                            st.write('')
                            st.write('Đặt $t = \\dfrac{\\pi}{4} - x$, khi đó:')
                            st.write('$\\qquad \\qquad \\qquad \\displaystyle I = \\int_0^{\\pi/4} \\ln\\left(1+\\tan\\left(\\frac{\\pi}{4}-x\\right)\\right)dx$')
                            st.write('Ngoài ra, áp dụng công thức $\\tan (\\alpha - \\beta)$, ta được:')
                            st.write('$\\qquad \\qquad \\qquad \\qquad \\displaystyle \\boxed{\\tan\\left(\\frac{\\pi}{4}-x \\right) \\; = \\; \\frac{1-\\tan x}{1+\\tan x} }$')
                            st.write('suy ra')
                            st.write('$\\qquad \\qquad \\begin{array}{rcl} \\displaystyle \\ln \\left( 1+\\tan\\left( \\frac{\\pi}{4}-x \\right) \\right) &=&  \\displaystyle \\ln \\left( 1 + \\frac{1 - \\tan x}{1 + \\tan x} \\right) \\\\ \\\\ &=& \\displaystyle \\ln \\left( \\frac{2}{1 + \\tan x} \\right) \\\\ \\\\ &=& \\ln 2 - \\ln \\left( 1 + \\tan x \\right) \\end{array}$')
                        with cright:
                            st.write('')
                            st.write('')
                            st.write('')
                            st.write('')
                            st.write('Do đó')
                            st.write('$\\qquad \\qquad \\begin{array}{rcl} I &=& \\displaystyle \\int_0^{\\pi / 4} \\left( \\ln 2 - \\ln \\left( 1 + \\tan x \\right) \\right) dx \\\\ \\\\ &=& \\displaystyle \\quad \\dfrac{\\pi \\cdot \\ln 2}{4} \\, - \\, I \\end{array}$')
                            st.write('dẫn đến')
                            st.write('$\\qquad \\qquad \\qquad \\qquad \\quad 2I \\; = \\; \\dfrac{\\pi \\cdot \\ln 2}{4}$')
                            st.write('Vậy')
                            st.write('$\\qquad \\qquad \\qquad \\qquad \\quad \\boxed{I \\; = \\; \\dfrac{\\pi \\cdot \\ln 2}{8} }$')

        with st.expander('**:green[Câu 4]**'):
            c1, c2 = st.columns([1, 2], gap='large')
            with c1:
                st.write('Tính')
                st.write('$\\qquad \\qquad \\displaystyle \\dfrac{d}{dx} \\left( \\sinh x + \\cosh x \\right) dx$')
                trig_key = f"see_answer_{level}_{topic}_4"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    st.write('**:green[SOLUTION]**')
                    st.write('$\\quad$ Nhắc lại định nghĩa một số hàm **:red[hyperbolic]** được sử dụng trong bài này qua các hàm mũ $e^x$ và $e^{-x},$')
                    st.write('$\\qquad \\qquad \\boxed{\\sinh x = \\dfrac{e^x - e^{-x}}{2}}\\;$ và $\\; \\boxed{\\cosh x = \\dfrac{e^x + e^{-x}}{2}}$')
                    with c2:
                        st.write('')
                        st.write('Đầu tiên, ta có')
                        st.write('$\\qquad \\qquad \\dfrac{d}{dx} \\left( \\sinh x \\right) \\; = \\; \\dfrac{d}{dx} \\left( \\dfrac{e^x - e^{-x}}{2} \\right) \\; = \\; \\dfrac{1}{2} \\cdot \\dfrac{d}{dx} \\left( e^{x} - e^{-x} \\right) \\; = \\; \\dfrac{1}{2} \\cdot \\left( e^{x} + e^{-x} \\right) \\; = \\; \\cosh x$')
                        st.write('tương tự,')
                        st.write('$\\qquad \\qquad \\dfrac{d}{dx} \\left( \\cosh x \\right) \\; = \\; \\dfrac{d}{dx} \\left( \\dfrac{e^x + e^{-x}}{2} \\right) \\; = \\; \\dfrac{1}{2} \\cdot \\dfrac{d}{dx} \\left( e^{x} + e^{-x} \\right) \\; = \\; \\dfrac{1}{2} \\cdot \\left( e^{x} - e^{-x} \\right) \\; = \\; \\sinh x$')
                        st.write('Do đó,')
                        st.write('$\\qquad \\qquad \\qquad \\qquad \\qquad \\qquad \\boxed{\\dfrac{d}{dx} \\left( \\sinh x + \\cosh x \\right) dx \\; = \\; \\sinh x + \\cosh x}$')

        with st.expander('**:green[Câu 5]**'):
            c1, c2 = st.columns([1, 2], gap='medium')
            with c1:
                st.write('Tính')
                st.write('$\\qquad \\qquad \\qquad \\displaystyle I \\; = \\;\\int_1^3 \\dfrac{dx}{e^x - 1} dx$')
                trig_key = f"see_answer_{level}_{topic}_5"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    st.write('**:green[SOLUTION]**')
                    st.write('Bài toán sẽ trở nên dễ dàng nếu bạn nhìn thấy cách :blue[biến đổi hàm dưới dấu tích phân]')
                    st.write('$\\qquad \\qquad \\quad \\color{Blue} \\boxed{\\dfrac{1}{e^x - 1} = \\dfrac{e^{-x}}{1 - e^{-x}} \\quad \\forall x \\in (1, 3)}$')
                    st.write('trước khi **:red[đặt ẩn phụ]**')
                    st.write('$\\qquad \\qquad \\qquad \\qquad \\qquad \\color{Red} \\boxed{t = 1 - e^{-x}}$')
                    with c2:
                        st.write('')
                        st.write('')
                        st.write('Lúc này, ta có')
                        st.write('$\\qquad \\qquad \\qquad \\qquad \\qquad dt = e^{-x} dx$')
                        st.write('''
                                    Tiếp theo, đổi cận tích phân:
                                    - Khi $x = 1 \\quad \\Longrightarrow \\; t = 1 - e^{-1} = \\dfrac{e-1}{e}$
                                    - Khi $x = 3 \\quad \\Longrightarrow \\; t = 1 - e^{-3} = \\dfrac{e^3-1}{e^3}$
                                ''')
                        st.write('Do đó')
                        st.write('$\\qquad \\qquad \\quad \\begin{array}{rcl} I \\; = \\; \\displaystyle \\int_{ (e-1)/e }^{ (e^3 - 1)/e^3 } \\dfrac{1}{t} \\, dt \\; = \\; \\ln \\left( \\dfrac{e^3 - 1}{e^3} \\right) - \\ln \\left( \\dfrac{e - 1}{e} \\right) &=& \\ln \\left( \\dfrac{e^3 - 1}{e^3} \\cdot \\dfrac{e-1}{e} \\right) \\\\ \\\\ &=& \\ln \\left( \\dfrac{e^3-1}{e-1} \\right) - \\ln e^2 \\; = \\; \\boxed{\\ln \\left( e^2 + e + 1 \\right) \\, - \\, 2} \\end{array}$')

        with st.expander('**:green[Câu 6]**'):
            c1, c2 = st.columns([1.21, 2.44], gap='medium')
            with c1:
                st.write('Tính')
                st.write('$\\qquad \\qquad \\qquad \\displaystyle I \\; = \\; \\iint_{D} \\left( x + 2y \\right) dx dy$')
                st.write('trong đó')
                st.write('$\\qquad D = \\lbrace (x,y) \\in \\mathbb{R}^2 : x > 0, \\; y > 0, \\; x + y < 3 \\rbrace$')
                trig_key = f"see_answer_{level}_{topic}_6"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    st.write('**:green[SOLUTION]**')
                    st.write('Từ định nghĩa của $D$, ta được:')
                    st.write('$\\qquad \\qquad \\boxed{0 < x < 3} \\quad$ và $\\quad \\boxed{0 < y < 3 - x}$')
                    with c2:
                        st.write('')
                        st.write('')
                        st.write('Ta có')
                        st.write('$\\qquad \\qquad \\begin{array}{rcl} I \\; = \\; \\displaystyle \\int_0^3 \\int_0^{3-x} (x + 2y) \\, dy \\, dx &=& \\displaystyle \\int_0^3 \\left( \\int_0^{3-x} (x+2y) \\, dy \\right) dx \\\\ \\\\ &=& \\displaystyle \\int_0^3 \\left( xy + y^2 \\right) \\Big \\vert_{0}^{3-x} dx \\\\ \\\\ &=& \\displaystyle \\int_0^3 \\left( x(x+3) + (x + 3)^2 \\right) dx \\\\ \\\\ &=& \\displaystyle \\int_0^3 (9 - 3x) \\, dx \\\\ \\\\ &=& \\boxed{\\dfrac{27}{2}} \\end{array}$')

        with st.expander('**:green[Câu 7 (khả vi Fréchet)]**'):
            c1, c2 = st.columns([1.21, 2.44], gap='small')
            with c1:
                st.write('Khảo sát tính khả vi Fréchet tại $(x, y) = (0, 0)$ của hàm số')
                st.write(r'$\qquad \quad \displaystyle f(x, y) = \begin{cases} \; \dfrac{x \, y}{x^2 + y^2} & (x, y) \neq (0, 0) \\[9pt] \qquad 0 & (x, y) = (0, 0) \end{cases}$')
                _, c, _ = st.columns([1,2,1], gap='medium')
                with c:
                    trig_key = f"see_answer_{level}_{topic}_7"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    st.write('**:blue[Reminder [Khảo sát khả vi Fréchet của $f$ tại $u_0 = (x_0, y_0)$]]**')
                    st.write('Tính')
                    st.write(r'$\qquad \quad \varepsilon(h) \, = \, \dfrac{f(u + h) - f(u_0) - h \, \left( \nabla f(u_0) \right)^T }{\Vert \vec{h} \Vert}$')
                    st.write(r"""
                                khi đó, 
                                - nếu $L = 0$ thì $f$ :blue[khả vi] tại $u_0$
                                - nếu $L \neq 0$ thì $f$ **:red[không]** khả vi tại $u_0$

                                trong đó:

                                $\qquad \qquad \qquad \displaystyle L = \lim_{\vec{h} \to \vec{0}} \varepsilon(h)$
                            """)

                    with c2:
                        st.write('**:green[SOLUTION]**')
                        cleft, cright = st.columns([5, 6], gap='medium')
                        with cleft:
                            st.write('- Bước 1. Tính các đạo hàm riêng của $f$ tại $u_0$, ta có')
                            st.write(r'$\qquad \quad \begin{array}{rlc} \dfrac{\partial f}{\partial x} (u_0) &=& \displaystyle \lim_{u\to 0} \dfrac{f(u_0 + u\cdot (1, 0))- f(u_0)}{u} \\[8pt] &=& \displaystyle \lim_{u \to 0} \dfrac{f(u, 0) - f(0, 0)}{u} \qquad \\[9pt] &=& 0 \end{array}$')
                            st.write(r'$\qquad$ và tương tự')
                            st.write(r'$\qquad \quad \begin{array}{rlc} \dfrac{\partial f}{\partial y} (u_0) &=& \displaystyle \lim_{u\to 0} \dfrac{f(u_0 + u\cdot (0, 1))- f(u_0)}{u} \\[8pt] &=& \displaystyle \lim_{u \to 0} \dfrac{f(0, u) - f(0, 0)}{u} \qquad \\[9pt] &=& 0 \end{array}$')
                            st.write(r'$\quad$ do đó')
                            st.write(r'$\qquad \qquad \quad \nabla f(u_0) = \left( \dfrac{\partial f}{\partial x} (u_0), \dfrac{\partial f}{\partial y} (u_0) \right) = (0, 0)$')
                            st.write(r'$\qquad \forall h=(h_1, h_2) \in \mathbb{R}^2$ suy ra $\color{Red} \boxed{h \, \left( \nabla f(u_0) \right)^T = 0}$')
                        with cright:
                            st.write(r'- Bước 2. Xác định công thức tường minh $\varepsilon (h),$ ta có:')
                            st.write(r'$\qquad \quad \begin{array}{rcl} \varepsilon(h) &=& \dfrac{f(u_0 + h) - f(u_0) - h \, \left( \nabla f(u_0) \right)^T}{\Vert h \Vert} \\[12pt] &=& \dfrac{f(h_1, h_2)-f(0,0)-0}{\sqrt{h_1^2 + h_2^2}} \\[12pt] &=& \dfrac{h_1 \, h_2}{(h_1^2 + h_2^2)^{3/2}} \end{array}$')
                            st.write(r'- Bước 3. Ta xét dãy $h_n = \left( \tfrac{1}{n}, \tfrac{1}{n} \right)$, ta thấy rằng:')
                            st.write(r'$\qquad \qquad \quad \; \displaystyle \lim_{n \to \infty} \varepsilon (h_n) \, = \, \lim_{n \to \infty} \dfrac{\tfrac{1}{n} \cdot \tfrac{1}{n}}{\left(\tfrac{1}{n^2} +\tfrac{1}{n^2}\right)^{3/2}} \, = \, \infty$')
                            st.write(r'$\quad$ nhưng $h_n \to (0,  0)$ hay')
                            st.write(r'$\qquad \qquad \qquad \displaystyle \boxed{ L \, = \, \lim_{h \to (0,0)} \varepsilon (h) \, = \, \lim_{n \to \infty} \varepsilon (h_n) \, \neq \, 0 }$')
                            st.write('Như vậy, $f$ không khả vi Fréchet tại $(0, 0).$')

        with st.expander('**:green[Câu 8 (polar coordinate)]**'):
            c1, c2 = st.columns([1, 3], gap='medium')
            with c1:
                st.write('Tính')
                st.write('$\\qquad \\qquad \\displaystyle I \\; = \\; \\iint_{D} \\left( x^2 + y^2 \\right) dx \\, dy$')
                st.write('trong đó')
                st.write('$\\qquad D = \\lbrace (x,y) \\in \\mathbb{R}^2 : 0 < x^2 + y^2 < 1 \\rbrace$')
                _, c, _ = st.columns([1,2,1], gap='medium')
                with c:
                    trig_key = f"see_answer_{level}_{topic}_8"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                if see_answer:
                    cleft, cright = st.columns([2, 3], gap='medium')
                    with cleft:
                        st.write('**:green[SOLUTION]**')
                        st.write('Bằng cách đổi biến **:blue[tọa độ cực (polar coordinate)]**')
                        st.write(r'$\qquad \qquad \qquad \begin{cases} x \; = \; r \, \cos \varphi \\[3pt] y \; = \; r \, \sin \varphi  \end{cases}$')
                        st.write('khi đó, miền $D$ được biến đổi thành')
                        st.write(r'$\qquad A = \big\lbrace (r, \varphi) \, : \; \varphi \in [0, 2\pi], \quad r \in (0, 1) \big\rbrace$')
                    with cright:
                        st.write('và')
                        st.write(r'$\qquad \quad \quad \quad \displaystyle \iint_D f(x, y) \, dx \, dy \; = \; \iint_A f(r \cos \varphi, r \sin \varphi) \cdot r \, dr \, d \varphi$')
                        st.write('Thay $f(x, y) = x^2 + y^2$, ta được')
                        st.write(r"$\qquad \qquad \begin{array}{rcl} I &=& \displaystyle \iint_{D} \left( x^2 + y^2 \right) \, dx \, dy \\[9pt] &=& \displaystyle \iint_{A} r^2 \cdot r \; dr \, d\varphi \; = \; \int_0^{2\pi} \int_0^1 r^3 dr \, d\varphi \; = \; \boxed{\dfrac{\pi}{2}} \end{array}$")

        with st.expander('**:green[Câu 9]**'):
            c1, c2 = st.columns([1, 2.88], gap='medium')
            with c1:
                st.write('Khảo sát tính khả vi Fréchet tại $(x_0, y_0) = (0, 0)$ của hàm số sau:')
                st.write(r'$\quad \displaystyle f(x, y) = \begin{cases} \; \dfrac{x_1 x_2}{\sqrt{x^2 + y^2}} & (x, y) \neq (0, 0) \\[11pt] \quad 0 & (x, y) = (0, 0) \end{cases}$')
                _, c, _ = st.columns([1,2,1], gap='medium')
                with c:
                    st.write('')
                    trig_key = f"see_answer_{level}_{topic}_9"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                if see_answer:
                    st.write('**:green[SOLUTION]**')
                    st.write('Tham khảo câu 7 ở trên; trước tiên, ta có')
                    st.write(r'$\qquad \qquad \begin{cases} \; \displaystyle \dfrac{\partial f}{\partial x} (0, 0) \; = \; \lim_{u \to 0} \dfrac{f(u, 0) - f(0,0)}{u} \; = \; 0 \\[9pt] \; \displaystyle \dfrac{\partial f}{\partial y} (0, 0) \; = \; \lim_{u \to 0} \dfrac{f(0, u) - f(0,0)}{u} \; = \; 0 \end{cases} \quad \Rightarrow \; \nabla f(0,0) \, = \, (0,0) \; \; \Rightarrow \; \boxed{h \cdot \nabla^T f(0,0) \, = \, 0, \quad \forall h \in \mathbb{R}^2}$')
                    st.write(r'$\forall h = (h_1, h_2)$, thì')
                    st.write(r'$\qquad \qquad \qquad \qquad \qquad \varepsilon(h_1, h_2) \; = \; \dfrac{f(h_1, h_2) - f(0,0) - (h_1, h_2) \cdot (0, 0)^T }{\sqrt{h_1^2 + h_2^2}} \; = \; \dfrac{h_1 \, h_2}{h_1^2 + h_2^2}$')
                    st.write(r'Xét dãy $h_n = \left( \tfrac{1}{n}, \tfrac{1}{n} \right)$, thì lần nữa $h_n \to (0, 0)$ khi $n \to \infty$ nhưng $\; \color{Red} \displaystyle \boxed{\lim_{n \to \infty} \varepsilon \left( \tfrac{1}{n}, \tfrac{1}{n} \right) \; = \; \lim_{n \to \infty} \dfrac{\tfrac{1}{n} \cdot \tfrac{1}{n} }{\tfrac{1}{n^2} + \tfrac{1}{n^2} } \; = \; \dfrac{1}{2}}$')
                    st.write('Do đó $f$ không khả vi Fréchet tại $ (0, 0)$')

        with st.expander('**:green[Câu 10]**'):
            c1, c2 = st.columns([1, 2.88], gap='medium')
            with c1:
                st.write('Khảo sát tính khả vi Fréchet tại $(x_0, y_0) = (1, 1)$ của hàm số sau')
                st.write(r'$\qquad \displaystyle f(x, y) = x^2 + y^3, \quad \forall (x, y) \in \mathbb{R}^2$')
                st.write('và tính đạo hàm theo hướng')
                st.write(r'$\qquad \qquad \qquad \quad D_a \, f(x_0, y_0)$')
                st.write('trong đó')
                st.write(r'$\qquad \qquad \qquad \quad \vec{a} = (1, \sqrt{2})$')
                _, c, _ = st.columns([1,2,0.6], gap='medium')
                with c:
                    st.write('')
                    trig_key = f"see_answer_{level}_{topic}_10"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                if see_answer:
                    st.write('**:green[SOLUTION]**')
                    st.write('Ta có')
                    st.write(r'$\qquad \qquad \qquad \qquad \qquad \nabla f(x, y) \, = \, \left( 2x, \, 3y^2 \right), \quad \forall (x, y) \in \mathbb{R}^2 \; \; \Rightarrow \; \; \nabla f(1, 1) = (2, 3)$')
                    st.write('do đó')
                    st.write(r'$\qquad \quad \varepsilon \, (h_1, h_2) \, = \, \dfrac{ \left[ (x_0 + h_1)^2 +(y_0 + h_2)^3 - \left( x_0^2 + y_0^3 \right) - \left( 2\, x_0 h_1 + 3\, y_0^2 h_2 \right) \right] \Big\vert_{(x_0, y_0) \, = \, (1,1)}}{\sqrt{h_1^2 + h_2^2}} \; = \, \boxed{\dfrac{h_1^2 \; + \; h_2^3 \; + \; 3 \, h_2^2 }{\sqrt{h_1^2 + h_2^2}} }, \quad \forall h=(h_1,h_2) \in \mathbb{R}^2$')
                    st.write('Mặt khác')
                    st.write(r'$\qquad \qquad \qquad \begin{array}{rcl} 0 \leq \vert \varepsilon(h) \vert \; = \; \dfrac{\Big\vert h_1^2 + h_2^3 + 3h_2^2 \Big\vert}{\sqrt{h_1^2 + h_2^2}} & \leq & \dfrac{\Big\vert h_1^2 \Big\vert}{\sqrt{h_1^2 + h_2^2}} + \dfrac{\Big\vert h_2^3 + 3h_2^2 \Big\vert}{\sqrt{h_1^2 + h_2^2}} \\[6pt] & \leq & \dfrac{|h_1|^2}{|h_1|} \; + \; \dfrac{\Big| h_2^3 + 3h_2^2 \Big|}{|h_2|} \; = \; |h_1| \, + \, \Big| h_2^2 + 3h_2 \Big| \; \to \, 0 \quad \text{ as } h \to (0, 0) \end{array}$')
                    st.write('Do đó, **:red[$f$ khả vi Fréchet tại $(1, 1)$]** và')
                    st.write(r'$\qquad \qquad \qquad \qquad \qquad \qquad \quad \color{Red} \boxed{\, D_a f(x_0, y_0) \; = \; a \cdot \nabla^T f(x_0, y_0) \, = \, \dfrac{\partial f}{\partial x}(1,1) + \sqrt{2} \cdot \dfrac{\partial f}{\partial y}(1,1) \, = \, 2 + 3\sqrt{2} \,}$')

        with st.expander('**:green[Câu 11 (Tích phân Chebyshev)]**'):
            c1, c2 = st.columns([1.21, 4.11], gap='medium')
            with c1:
                st.write('Tính')
                st.write(r'$\qquad \qquad I \; = \; \displaystyle \int \dfrac{x}{\sqrt{1 + \sqrt[3]{x^2}}} \, dx$')
                _, c, _ = st.columns([1,2,1], gap='medium')
                with c:
                    st.write('')
                    trig_key = f"see_answer_{level}_{topic}_11"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                if see_answer:
                    cleft, cright = st.columns([2.44, 2.88], gap='medium')
                    with cleft:
                        st.write("**:green[Reminder (Tích phân Chebyshev)]**")
                        st.write("Kỹ thuật này bàn về cách đặt ẩn phụ khi tích phân có dạng")
                        st.write(r'$\qquad \quad \quad \displaystyle \int x^{\alpha} \cdot \left( a + b \, x^{\beta} \right)^p \, dx, \quad \left( \alpha, \beta, p \in \mathbb{Q} \right)$')
                        st.write(r'''
                                    Theo đó:
                                    - Nếu $\color{Red} p \in \mathbb{Z} \;$ thì ta đặt

                                    $\qquad \qquad \color{Red} \boxed{x = t^k} \;$ với $k$ là mẫu số chung nhỏ nhất của $\alpha, \beta$ 
                                    - Nếu $\color{Blue} \dfrac{\alpha + 1}{\beta} \in \mathbb{Z} \;$ thì

                                    $\qquad \qquad \color{Blue} \boxed{t^{\lambda} = a + b \, x^{\beta} }, \;$ với $\lambda$ là mẫu số của $p$
                                    - Nếu $\color{Green} \left( \dfrac{\alpha + 1}{\beta} + p \right) \in \mathbb{Z} \;$ thì

                                    $\qquad \qquad \color{Green} \boxed{t^{\lambda} = \dfrac{a + b \, x^{\beta} }{x^{\beta}} } \;$ với $\lambda$ là mẫu số của $p$
                                ''')
                    with cright:
                        st.write('**:green[SOLUTION]**')
                        st.write('- Trở lại bài toán này, ta có')
                        st.write(r'$\qquad \qquad \qquad I \; = \; \displaystyle \int x \cdot \left( 1 + x^{2/3} \right)^{-1/2} \, dx$')
                        st.write('tương ứng với')
                        st.write(r'$\qquad \qquad \qquad \quad \alpha = 1, \; \beta = \dfrac{2}{3}, \; p = \dfrac{-1}{2}$')
                        st.write('- Do đó, ta sẽ đặt')
                        st.write(r'$\qquad \quad \quad \color{Blue}{t^2 \; = \; 1 + x^{2/3}} \; \Rightarrow \; x^2 = \left( t^2 - 1 \right)^3 \; \Rightarrow \; dx = \dfrac{3t(t^2-1)^2}{x} \, dt$')
                        st.write(r'vì $\lambda = 2$ là mẫu số trong $p = \dfrac{-1}{2}$. Cuối cùng,')
                        st.write(r'$\qquad \begin{array}{rcl} I \; = \; \displaystyle \int \dfrac{3t \, (t^2-1)^2}{t} \, dt & = & \displaystyle 3 \int \left( t^4 - 2t^2 + 1 \right) \, dt \\[9pt] &=& \color{Blue} \boxed{\dfrac{3t^5}{5} - 2t^3 +3t + C} \end{array}$')

        with st.expander('**:green[Câu 12]**'):
            c1, c2 = st.columns([1.21, 2.88], gap='small')
            with c1:
                st.write('Tính')
                st.write(r'$\quad \; I \, = \, \displaystyle \int \left( \dfrac{1}{\sqrt{x}\cdot \left(1+\sqrt[4]{x} \right)^2} + \dfrac{1}{x^4 \cdot \sqrt{1+x^2}} \right) dx$')
                _, c, _ = st.columns([1,2,1], gap='medium')
                with c:
                    st.write('')
                    trig_key = f"see_answer_{level}_{topic}_12"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                if see_answer:
                    cleft, cright = st.columns([6, 5], gap='medium')
                    with cleft:
                        st.write(r"""
                                    **:green[SOLUTION]**

                                    - Tiếp tục sử dụng tích phân Chebyshev, ta sẽ tách $I = I_1 + I_2$, trong đó

                                    $\qquad \displaystyle I_1 = \int \dfrac{1}{\sqrt{x}\cdot \left(1+\sqrt[4]{x} \right)^2} \, dx \; = \; \int x^{-1/2} \left( 1 + x^{1/4} \right)^{-2} dx$

                                    và tương tự

                                    $\qquad \quad \displaystyle I_2 = \int \dfrac{1}{x^4 \cdot \sqrt{1 + x^2}} \, dx \; = \; \int x^{-4} \left( 1 + x^2 \right)^{-1/2} dx$

                                    - Với $I_1$, lúc này ta có các hệ số 

                                    $\qquad \qquad \qquad \quad \color{Red} \boxed{\alpha_1 = \dfrac{-1}{2}, \; \beta_1 = \dfrac{1}{4}, \; p = -2}$

                                    nên $p \in \mathbb{Z}$ (đây là dạng 1 đã trình bày trong Câu 11 trước đó) nên ta đặt 

                                    $\qquad \qquad \qquad \quad \quad \color{Red} \boxed{x = t^4} \; \Rightarrow \begin{cases} dx = 4t^3 dt \\[4pt] \, t = \sqrt[4]{x} \end{cases}$

                                    và do đó $I_1$ trở thành

                                    $\qquad \begin{array}{rcl} I_1 \, = \, \displaystyle \int \dfrac{4 t^3}{t^2 (1 + t)^2} \, dt &=& \displaystyle 4 \int \left[ \dfrac{1}{1+t} -\dfrac{1}{(1+t)^2} \right] dt \\[14pt] &=& 4 \left[ \ln (1+t) - \dfrac{1}{1+t} \right] + C_1 \\[14pt] &=& \color{Red} \boxed{4 \ln(1 +\sqrt[4]{x}) -\dfrac{1}{1+\sqrt[4]{x}} + C_1} \end{array}$
                                """)
                    with cright:
                        st.write(r"""
                                    - Tương tự, $I_2$ có các hệ số

                                    $\qquad \qquad \qquad \color{Green} \boxed{\alpha_2 = -4, \; \beta_2 = 2, \; p = \dfrac{-1}{2}}$

                                    do đó ta sẽ đặt ẩn phụ (theo dạng 3)

                                    $\qquad \qquad \color{Green} \boxed{u^2 = \dfrac{1+x^2}{x^2}} \; \Rightarrow \begin{cases} x \, dx \; = \, \dfrac{-u \, du}{(u^2-1)^2} \\[9pt] \, x^{-2} \, = \, u^2-1 \\[6pt] \, u \, = \; \dfrac{\sqrt{1+x^2}}{x} \end{cases}$

                                    dẫn đến

                                    $\qquad \begin{array}{rcl} I_2 & = & \displaystyle \int \left( \dfrac{1}{x^2} \right)^3 \cdot \dfrac{x}{\sqrt{1+x^2}} \cdot x \, dx \\[11pt] &=& \displaystyle \int \left( 1 - u^2 \right)^3 \cdot \dfrac{1}{u} \cdot \dfrac{-u \, du}{\left( 1-u^2 \right)^2} \\[10pt] &=& u \, - \, \dfrac{1}{3} u^3 \, + \, C \\[6pt] &=& \color{Green} \boxed{\dfrac{\sqrt{1+x^2}}{x} \, - \, \dfrac{1}{3} \dfrac{\left( 1+x^2 \right)^{3/2}}{x^3} \, + \, C_2} \end{array}$

                                    Cuối cùng, ta được

                                    $\qquad \boxed{\begin{array}{rcl} I &=& \dfrac{\sqrt{1+x^2}}{x} \, - \, \dfrac{\left( 1+x^2 \right)^{3/2}}{3 \, x^3} \; +\\[3pt] & & + \; 4 \ln(1 +\sqrt[4]{x}) -\dfrac{1}{1+\sqrt[4]{x}} \, + \, C \end{array}}$
                                """)

        with st.expander('**:green[Câu 13]**'):
            c1, c2 = st.columns([1, 3], gap='medium')
            with c1:
                st.write('Tính')
                st.write(r'$\qquad I \; = \; \displaystyle \int_0^1 \dfrac{x^2 + e^x + 2x^2 e^x}{1 + 2 e^x} \, dx$')
                _, c, _ = st.columns([1,4,1], gap='medium')
                with c:
                    st.write('')
                    trig_key = f"see_answer_{level}_{topic}_13"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                if see_answer:
                    st.write('**:green[SOLUTION]**')
                    st.write('Ta có')
                    st.write(r"$\qquad \qquad \begin{array}{rcl} \dfrac{x^2 + e^x + 2x^2 e^x}{1 + 2 e^x} \; = \; \dfrac{x^2(1+2e^x)}{1+2e^x} \, + \, \dfrac{e^x}{1+2e^x} \; \; \Rightarrow \; \; I &=& \displaystyle \int_0^1 x^2 \, dx \, + \, \int_0^1 \dfrac{e^x}{1+2e^x}\, dx \\[11pt] &=& \left( \dfrac{x^3}{3} \; + \; \dfrac{1}{2} \, \ln \left( 1 + 2e^x \right) \right) \Big\vert_0^1 \; = \; \boxed{ \, \dfrac{1}{3} \, + \, \dfrac{1}{2} \, \ln \left( \tfrac{1+2e}{3} \right) \,} \end{array}$")

        with st.expander('**:green[Câu 14]**'):
            c1, c2 = st.columns([1, 4.11], gap='medium')
            with c1:
                st.write('Tính')
                st.write(r'$\qquad I \; = \; \displaystyle \int_1^2 \dfrac{x^3 + 3 \ln x}{(1 + x)^3} \, dx$')
                _, c, _ = st.columns([1,4,1], gap='medium')
                with c:
                    st.write('')
                    trig_key = f"see_answer_{level}_{topic}_14"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                if see_answer:
                    cleft, cright = st.columns([1, 2.44], gap='medium')
                    with cleft:
                        st.write('**:green[SOLUTION]**')
                        st.write('Ta sẽ tách tích phân thành $2$ phần với')
                        st.write(r'$\qquad \qquad \qquad I \; = \; I_1 \, + \, I_2$')
                        st.write('trong đó')
                        st.write(r'$\qquad \qquad I_1 \; = \; \displaystyle \int_1^2 \dfrac{x^3}{(1 + x)^3} \, dx$')
                        st.write('và')
                        st.write(r'$\qquad \qquad I_2 \; = \; \displaystyle \int_1^2 \dfrac{3 \ln x}{(1 + x)^3} \, dx$')
                    with cright:
                        st.write('Với $I_1$, ta đặt $t = 1+x$, khi đó')
                        st.write(r'$\qquad \qquad \qquad \qquad \qquad \begin{cases} \, x \, = t-1 \\[4pt] dx = dt \end{cases} \;$ và $\; \begin{cases} x=1 \;\; \Rightarrow \;\; t=2 \\[3pt] x=2 \;\; \Rightarrow \;\; t=3 \end{cases}$')
                        st.write('do đó:')
                        st.write(r'$\qquad \qquad \qquad \displaystyle I_1 \; = \; \int_2^3 \dfrac{(t-1)^3}{t^3} \,dt \; = \; \int_2^3 \left( 1 - \dfrac{3}{t} + \dfrac{3}{t^2} - \dfrac{1}{t^3} \right) dt \; = \; 3 \ln 2 \, - \, 3 \ln 3 \, + \, \dfrac{103}{72}$')
                        st.write(r'Với $I_2$, ta sử dụng **tích phân từng phần**, bằng cách đặt')
                        st.write(r'$\qquad \qquad \qquad \qquad \qquad \begin{cases} \; u = \quad \ln x \qquad \Rightarrow \; du = \dfrac{dx}{x} \\[6pt] dv = \dfrac{dx}{(1+x)^3} \; \; \Rightarrow \; \; v = \dfrac{-1}{2(x+1)^2} \end{cases} \quad$')
                        st.write('Khi đó')
                        st.write(r"$\quad \quad \begin{array}{rcl} \displaystyle I_2 \; = \; 3\int_1^2 v \, du & = & \displaystyle 3 \left[ \dfrac{- \ln x}{2(1+x)^2} \Big\vert_1^2 \, + \, \dfrac{1}{2} \int_1^2 \dfrac{1}{x\cdot(1 + x)^2} dx \right] \\[11pt] &=& \displaystyle 3 \left[ \; \dfrac{\ln 2}{18} \;\; + \;\; \dfrac{1}{2}\int_1^2\left( \dfrac{1}{x} \, - \dfrac{1}{x+1} \, - \, \dfrac{1}{(1+x)^2} \right) \, dx\right] \\[11pt] &=& \displaystyle \dfrac{\ln 2}{6} \; \; + \; \; \dfrac{3}{2} \cdot\left( \ln x \, - \, \ln (x+1) \, + \, \dfrac{1}{1+x} \right) \Big\vert_1^2 \;\;\; = \;\; \dfrac{17 \ln 2}{6} \, - \, \dfrac{3\ln3}{2} \, - \, \dfrac{1}{4} \end{array}$")
                        st.write(r'Rút gọn, ta được $\boxed{I \; = \; \dfrac{85}{72} \, + \, \dfrac{35}{6}\ln2 - \dfrac{9}{2} \ln 3}$')

    elif level == 'Trung bình':
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns([1.21, 4.11], gap='large')
            with c1:
                st.write('Tính')
                st.write(r'$\qquad \displaystyle I \, = \, \int_0^{1} \left( e^{x + x^2} + e^{x + \sqrt{x}} \right) dx$')
                _, c, _ = st.columns([1,4,1], gap='medium')
                with c:
                    st.write('')
                    trig_key = f"see_answer_{level}_{topic}_1"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                if see_answer:
                    cleft, cright = st.columns([1, 2], gap='medium')
                    with cleft:
                        st.write("**:green[SOLUTION]**")
                        st.write("Ta sẽ tách thành $I = I_1 + I_2$, trong đó")
                        st.write(r"$\qquad \qquad I_1 \, = \, \displaystyle \int_0^1 e^{x + x^2} \, dx$")
                        st.write(r'$\;$ và')
                        st.write(r"$\qquad \qquad I_2 \, = \, \displaystyle \int_0^1 e^{x + \sqrt{x}} \, dx$")
                        st.write('Với $I_2$, ta đặt')
                        st.write(r'$\qquad \; t = \sqrt{x} \quad \Rightarrow \quad \begin{cases} \, x \; = \; t^2 \\[3pt] \, dx = \; 2t \, dt\end{cases}$')
                    with cright:
                        st.write('Đổi cận theo $t$,')
                        st.write(r'$\qquad \qquad \qquad \begin{cases} x=0 \;\; \Rightarrow \;\; t=0 \\[3pt] x=1 \;\; \Rightarrow \;\; t=1 \end{cases} \;\; \Longrightarrow \; \displaystyle \boxed{I_2 \; = \; \int_0^1 e^{t + t^2} \cdot 2t \, dt}$')
                        st.write(r'và do đó')
                        st.write(r'$\qquad \qquad I \; = \; \displaystyle \int_0^1 e^{x+x^2} \, dx + \int_0^1 2t \, e^{t + t^2} \, dt \; = \; \int_0^1 \left( 1+2u \right) \cdot e^{u+u^2} \, du$')
                        st.write(r'Bằng cách đặt ẩn phụ lần nữa với $\boxed{v \, = \, u + u^2} \;$, ta được')
                        st.write(r'$\qquad \qquad \displaystyle \begin{cases} \; d v \; = \; (1+2u) \,du \\[3pt] (u = 0) \; \Rightarrow \; (v=0) \\[3pt] (u = 1) \; \Rightarrow \; (v=2) \end{cases} \quad \Longrightarrow \quad \boxed{\, I \; = \; \int_0^2 e^v \, dv \; = \; e^2 - 1 \,}$')

        with st.expander('**:green[Câu 2 (chain rule for derivatives)]**'):
            c1, c2 = st.columns([1, 3], gap='medium')
            with c1:
                st.write('Tính đạo hàm của $\\ln(\\tan x)$ theo $\\sin^{-1} \\left( e^x \\right)$')
                _, c, _ = st.columns([1,4,1], gap='medium')
                with c:
                    st.write('')
                    trig_key = f"see_answer_{level}_{topic}_2"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                if see_answer:
                    cleft, cright = st.columns([2, 3], gap='medium')
                    with cleft:
                        st.write('**:blue[Reminder]**')
                        st.write(r'Cho $y, u, v: \; \mathbb{R} \to \mathbb{R}$ là các hàm số theo $x$.')
                        st.write('Khi đó:')
                        st.write(r" và $\; \begin{array}{l} \dfrac{d \, y}{d \, u} \; = \; \dfrac{y'(x)}{u'(x)} \\[18pt] \dfrac{d}{dx} \left[ \arcsin (v(x)) \right] =\dfrac{v'(x)}{\sqrt{1 - v^2(x)}} \end{array}$")
                    with cright:
                        st.write('**:green[SOLUTION]**')
                        st.write('Áp dụng vào bài toán này, ta có')
                        st.write(r"$\qquad \begin{cases} y \, = \, \ln(\tan x) \quad \Rightarrow \quad y'(x) \, = \, \dfrac{2}{\sin 2x} \\[9pt] u \, = \, \arcsin (e^x) \; \; \Rightarrow \quad u'(x) \, = \, \dfrac{e^x}{\sqrt{1-e^{2x}}} \end{cases} \quad \Longrightarrow \; \boxed {\, \dfrac{d y}{du} \; = \; \dfrac{2 \, \sqrt{1-x^2}}{e^x \, \sin 2x} \,}$")
                        st.write(r'Điều kiện xác định: $\boxed{e^x < 1, \quad \tan x > 0}$')

        with st.expander('**:green[Câu 3 (Implicit Function Theorem)]**'):
            c1, c2 = st.columns([1.1, 4.11], gap='small')
            with c1:
                st.write("Tính $z^{'}_x$ và $z^{'}_y$, tại")
                st.write(r"$\qquad \qquad (x_0, y_0) = (-\pi, \pi)$")
                st.write('biết rằng $z = z(x, y)$ thỏa')
                st.write(r'$\qquad \quad xyz \, = \, \sin(x + y + z)$')
                _, c, _ = st.columns([1,4,1], gap='medium')
                with c:
                    st.write('')
                    trig_key = f"see_answer_{level}_{topic}_3"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                if see_answer:
                    cleft, cright = st.columns([6, 5.5], gap='medium')
                    with cleft:
                        st.write('**:blue[Reminder (Định lý hàm ẩn)]**')
                        st.write(r'Cho $F(x, y, z)$ là hàm liên tục và khả vi trên lân cận $(x_0, y_0, z_0)$ và')
                        st.write(r"$\qquad \qquad \qquad F_z (x_0, y_0, z_0) \, = \, \dfrac{\partial F}{\partial z} (x_0, y_0, z_0) \; \neq \; 0$")
                        st.write(r'Khi đó, tồn tại duy nhất hàm khả vi $z = \varphi(x, y)$ sao cho $z_0 = \varphi(x_0, y_0)$ và')
                        st.write(r"$\qquad \qquad \qquad \qquad \quad F(x, y, \varphi(x, y)) \, = \, 0$")
                        st.write('quanh lân cận $(x_0, y_0)$. Ngoài ra')
                        st.write(r"$\quad \quad z_x' (x, y) = \dfrac{- \, \tfrac{\partial F}{\partial x}}{\tfrac{\partial F}{\partial z}} (x,y,\varphi(x,y)) \;$ và $\; z_y' (x, y) = \dfrac{-\, \tfrac{\partial F}{\partial y}}{\tfrac{\partial F}{\partial z}} (x,y,\varphi(x,y))$")
                    with cright:
                        st.write('**:green[SOLUTION]**')
                        st.write('Trở lại bài toán này, ta đặt')
                        st.write(r"$\qquad \qquad F(x,y,z) = xyz - \sin(x+y+z)$")
                        st.write(r'và thay $(x_0,y_0)=(-\pi, \pi)$ ta được')
                        st.write(r"$\qquad \; \begin{cases} z_0 \; = \; z(x_0, y_0) \; = \; 0 \\[3pt] F_x \; = \; yz - \cos(x+y+z) \\[3pt] F_y \; = \; xz - \cos(x+y+z) \\[3pt] F_z \; = \; xy - \cos(x+y+z) \\[3pt] \end{cases} \; \; \Rightarrow \; \; \boxed{\begin{cases} z_x'(x_0, y_0) = \dfrac{-1}{\pi^2 + 1} \\[9pt] z_y'(x_0, y_0) = \dfrac{-1}{\pi^2 + 1} \end{cases}}$")

        with st.expander("**:green[Câu 4 (Green's Theorem)]**"):
            c1, c2 = st.columns([1, 4.11], gap='medium')
            with c1:
                st.write('Tính')
                st.write(r'$\quad \displaystyle I \; = \; \oint_{C} \left( xy dx \, + \, x^2 y^3 dy \right)$')
                st.write('trong đó $C$ là tam giác tạo bởi các điểm $(0, 0), (1, 0)$, và $(1, 2)$')
                _, c, _ = st.columns([1,4,1], gap='medium')
                with c:
                    st.write('')
                    trig_key = f"see_answer_{level}_{topic}_4"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                if see_answer:
                    cleft, _, cright, _ = st.columns([3.5, 0.2, 5.5, 0.2], gap='small')
                    with cleft:
                        st.write('**:blue[Reminder (Định lý Green)]**')
                        st.write(r'''
                                    Let $C$ be a :blue[positively oriented, piecewise smooth, simple closed] curve in a plane, 
                                    and let $\Omega$ be the region bounded by $C$. 
                                    
                                    If $P$ and $Q$ are functions of $(x, y)$ defined on an open region containing $\Omega$ and 
                                    have continuous partial derivatives there, 
                                    
                                    Then

                                    $\qquad \displaystyle \oint_{C} \left( P dx +Q dy \right) \; = \; \iint_{\Omega} \left( \dfrac{\partial Q}{\partial x} \, - \, \dfrac{\partial P}{\partial y}  \right) \, dA$

                                    where the path of integration along $C$ is :red[counterclockwise]
                                ''')
                    with cright:
                        st.write(r'''
                                    **:green[SOLUTION]**

                                    - Trở lại bài toán, $C$ là tam giác tạo bởi $3$ đỉnh nên là một đường cong kín, định hướng dương và 
                                    trơn từng khúc (thỏa yêu cầu của định lý Green); với miền $\Omega$ xác định bởi

                                    $\qquad \qquad \qquad \Omega \, = \, \Big \lbrace (x,y) \in \mathbb{R}^2 : \; 0 \leq x \leq 1, \; 0 \leq y \leq 2x \Big \rbrace$

                                    - Hơn nữa, $C$ có chiều đi tuần tự qua $3$ điểm $(0, 0) \to (1, 0) \to (1, 2) \to (0,0)$ nên đây là chiều ngược chiều kim đồng hồ (không đổi dấu kết quả tích phân) ta có

                                    $\qquad \qquad \qquad \qquad \begin{cases} P(x,y) = \; xy \quad \Rightarrow \; \; \dfrac{\partial P}{\partial y} = x \\[9pt] Q(x,y) = x^2 y^3 \; \Rightarrow \; \; \dfrac{\partial Q}{\partial x} = 2xy^3 \end{cases}$

                                    - Do đó,

                                    $\qquad \qquad \begin{array}{rcl} I \, = \displaystyle \int_0^1 \int_0^{2x} \left(2xy^3 - x \right) \, dy \, dx & = & \displaystyle \int_0^1 \left( \tfrac{1}{2}x \, y^4 \, - \, xy \right) \Big\vert_0^{y\,=\,2x} \, dx \\[11pt] & = & \displaystyle \int_0^1 \Big( 8x^5 \, - \, 2x^2 \Big) \, dx \; = \; \boxed{\, \dfrac{2}{3} \,} \end{array}$
                                ''')

        with st.expander('**:green[Câu 5]**'):
            c1, _, c2 = st.columns([1.21, 0.15, 3.2], gap='small')
            with c1:
                st.write('Tính')
                st.write(r'$\qquad \displaystyle I \; = \; \oint_{C} \left( y^3 \, dx \; - \; x^3 \, dx \right)$')
                st.write('trong đó $C$ là đường tròn (bán kính $2$, với tâm tại gốc tọa độ) có hướng theo chiều kim đồng hồ')
                c11, c12 = st.columns([2, 3])
                with c11:
                    st.write('')
                    st.write('')
                    st.write('')
                    trig_key = f"see_answer_{level}_{topic}_5"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
                    st.write('')
                    st.write('')
                    st.write('')                    
                with c12:
                    img_path = Path(__file__).parent / "assets" / "Vi_TP/medium" / f"pic_05.png"
                    if img_path.exists():
                        st.image(img_path)
            with c2:
                if see_answer:
                    cleft, _, cright = st.columns([6.5, 0.1, 5], gap='small')
                    with cleft:
                        st.write('**:green[SOLUTION]**')
                        st.write('Ta lại tiếp tục sử dụng Định lý Green, với')
                        st.write(r"$\qquad \qquad \begin{cases} P(x,y) = \; y^3 \\[6pt] Q(x,y) = -x^3 \end{cases} \quad \Rightarrow \quad \dfrac{\partial Q}{\partial x} \, - \, \dfrac{\partial P}{\partial y} \; = \; -3 \Big( x^2 +y^2 \Big)$")
                        st.write("Áp dụng Green's Theorem, vì đường cong $C$ có hướng clockwise, ngược với chiều dương của Green's Theorem nên")
                        st.write(r"$\qquad \qquad \displaystyle I \; = \; - \iint_{\Omega} \left( \dfrac{\partial Q}{\partial x} \, - \, \dfrac{\partial P}{\partial y}  \right) \, dA \; = \; 3 \iint_{\Omega} \big( x^2 + y^2 \big) \, dA$")
                        st.write('trong đó:')
                        st.write(r'$\qquad \qquad \qquad \qquad \Omega \; = \; \big\lbrace (x,y) : \; x^2 + y^2 \leq 4 \big\rbrace$')
                    with cright:
                        st.write('Đổi biến tọa độ cực, với')
                        st.write(r'$\qquad \qquad \qquad \quad \begin{cases} \; x \; = \; r \, \cos \varphi \\[2pt] \; y \; = \; r \, \sin \varphi \\[2pt] \end{cases}$')
                        st.write('ta được')
                        st.write(r"$\qquad \begin{array}{rcl} I & = & \displaystyle 3 \iint_{\Omega} \big( x^2 + y^2 \big) \, dA \\[14pt] &=& \displaystyle 3 \int_0^{2\pi} \int_0^2 r^2 \cdot \left( r \cdot dr\, d\varphi \right) \\[14pt] &=& \displaystyle 3 \int_0^{2\pi} \left( \dfrac{r^4}{4} \right)\Big|_0^{r \, = \, 2} \, d \varphi \; = \; \boxed{24 \pi} \end{array}$")

        with st.expander('**:green[Câu 6]**'):
            c1, c2 = st.columns([0.95, 2.88], gap='medium')
            with c1:
                st.write('Sử dụng định lý Stokes để tính tích phân mặt:')
                st.write(r'$\qquad \qquad \displaystyle I = \iint_S \left( \nabla \times \vec{F} \right) \cdot d\vec{S}$')
                st.write('trong đó:')
                st.write(r'$\qquad \qquad \vec{F} \; = \; 2z \vec{i} \, + \, x \vec{j} \, + \, y^2 \vec{k}$')
                st.write('và $S$ là phần mặt paraboloid')
                st.write(r'$\qquad \quad z \, = \, 4 - x^2 - y^2, \quad z \ge 0,$')
                st.write('được định hướng theo chiều pháp tuyến hướng lên trên.')
                _, c, _ = st.columns([1,2,1], gap='medium')
                with c:
                    st.write('')
                    trig_key = f"see_answer_{level}_{topic}_6"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                if see_answer:
                    cleft, _, cmid, _, cright = st.columns([3, 0.3, 3.4, 0.1, 3.2], gap='small')
                    with cleft:
                        st.write(r'''
                                    **:blue[Reminder (Định lý Stokes)]**

                                    Cho $S$ là mặt định hướng trơn (hoặc trơn từng mảnh) có biên $C = \partial S$ là đường cong đóng 
                                    định hướng dương tương thích với hướng của $S$. 
                                    
                                    Nếu $\vec{F}$ là trường vectơ có các thành phần khả vi liên tục trên một miền mở chứa $S$, thì

                                    $\qquad \; \displaystyle \iint_S (\nabla \times \vec{F}) \cdot d\vec{S} = \oint_C \vec{F} \cdot d\vec{r}.$

                                    **:green[SOLUTION]**

                                    Trở lại bài toán,
                                    - **Bước 1.** Tính $\text{curl } \vec{F}$, ta có

                                    $\qquad \quad \begin{array}{rcl} \nabla \times \vec{F} &=& \begin{vmatrix} \mathbf{i} & \mathbf{j} & \mathbf{k} \\[3pt] \partial_x & \partial_y & \partial_z \\[3pt] 2z & x & y^2 \end{vmatrix} \\[19pt] &=& \quad \langle 0,\, 2,\, 1 \rangle \end{array}$
                                ''')
                    with cmid:
                        st.write(r'''
                                    - **Bước 2.** Tham số hóa biên $C$,

                                    $\qquad \quad \begin{cases} \, \vec{r}(t) = (2\cos t,\ 2\sin t,\ 0)\\[3pt] \; t \; \in \, [0, 2\pi] \end{cases}$

                                    $\quad$ hướng ngược chiều kim đồng hồ (khi nhìn từ trên xuống)

                                    $\qquad \qquad \vec{r}'(t) = (-2\sin t,\ 2\cos t,\ 0).$

                                    $\quad$ Trên $C(z=0)$, ta có

                                    $\qquad \quad \vec{F}(\vec{r}(t)) = \langle 0,\ 2\cos t,\ 4\sin^2 t \rangle$

                                    $\quad$ do đó:

                                    $\qquad \begin{array}{rcl} \vec{F} \cdot \vec{r}'(t) &=& 0\cdot(-2\sin t) \\[2pt] && \; + \, (2\cos t)(2\cos t) \\[2pt] && \; + \, (4\sin^2 t)\cdot 0 \\[6pt] &=& 4\cos^2 t \end{array}$
                                ''')
                        with cright:
                            st.write(r"""
                                        - **Bước 3.** Tính tích phân đường

                                        $\quad \begin{array}{rcl} \displaystyle \oint_C \vec{F} \cdot d\vec{r} &=& \displaystyle \int_0^{2\pi} 4\cos^2 t\, dt \\[14pt] &=& \displaystyle 4\int_0^{2\pi} \frac{1+\cos 2t}{2}\, dt \\[14pt] &=& \displaystyle 2\int_0^{2\pi} (1 + \cos 2t)\, dt \\[14pt] &=& 2\left[ t + \frac12\sin 2t \right]_0^{2\pi} \\[9pt] &=& 4\pi \end{array}$
                                    """)
                            img_path = Path(__file__).parent / "assets" / "Vi_TP/medium" / f"pic_06.png"
                            if img_path.exists():
                                st.image(img_path)

    elif level == 'Khó':
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns([1.21, 4.11], gap='medium')
            with c1:
                st.write("""
                            A `cube of ice` **melts without changing shape** at `uniform rate` 4cm3/min. 
                            
                            Find the rate of change of the surface area of the cube when the volume is 125 cm3.
                        """)
                _, c, _ = st.columns([1,4,1], gap='medium')
                with c:
                    st.write('')
                    trig_key = f"see_answer_{level}_{topic}_1"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))                
            with c2:
                if see_answer:
                    cleft, cright = st.columns([1, 3], gap='small')
                    with cleft:
                        st.write('')
                        st.write('')
                        st.write('')
                        img_path = Path(__file__).parent / "assets" / "Vi_TP/hard" / f"pic_01.png"
                        if img_path.exists():
                            st.image(img_path)
                            st.caption('Hình minh họa')
                    with cright:
                        st.write('**:green[SOLUTION]**')
                        st.write("Look at the image beside, we obtain")
                        st.latex(r" \frac{d \, S}{d \, V} \; = \; 4 V^{-1/3} ")
                        st.write("Apply to the derivative formula for a `composite function`, then")
                        st.latex(r" \frac{d \, S}{d \, t} \; = \;  \frac{d \, S}{d \, V} \cdot \frac{d \, V}{d \, t} \; = \; -16 \cdot V^{-1/3} \; = \; -3.2 \; \left( cm^2 / \text{min} \right) ")
                        st.success(r"So, when $V = 125$ cm3, then the rate of change of the surface area of the cube is $-3.2$ cm2 / minute. ")

        with st.expander('**:green[Câu 2]**'):
            c1, c2 = st.columns([1.21, 4.11], gap='large')
            with c1:
                st.write(r'Cho $a \in \mathbb{R} \backslash \left\{ 0 \right\}$ và $n \in \mathbb{N}$, tính')
                st.write(r'$\qquad \quad \displaystyle I_{a, \, n} = \int_0 x^n e^{a x} \, dx$')
                st.write('theo $a$ và $n$')
                _, c, _ = st.columns([1,4,1], gap='medium')
                with c:
                    st.write('')
                    trig_key = f"see_answer_{level}_{topic}_2"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))                
            with c2:
                if see_answer:
                    cleft, cright = st.columns([2, 3], gap='small')
                    with cleft:
                        st.write("**:green[SOLUTION]**")
                        st.write(r'Với mỗi $a \in \mathbb{R}$')
                        st.write('- Khi $n = 0$, ta có')
                        st.write(r'$\qquad \qquad \quad \displaystyle I_0 \; = \; \int e^{ax} \, dx \; = \; \dfrac{1}{a} e^{ax}$')
                        st.write('- Với $n > 0$ bất kỳ, dùng tích phân từng phần với')
                        st.write(r'$\qquad \quad \begin{cases} \; u = x^n \\[3pt] \, dv = e^{ax} dx \end{cases} \quad \Rightarrow \; \begin{cases} \; du = nx^{n-1} \\[3pt] \, v = \tfrac{1}{a} e^{ax} dx \end{cases}$')
                    with cright:
                        st.write('ta được')
                        st.write(r'$\qquad \quad \displaystyle I_n \; = \; \int x^n e^{ax} \, dx \; = \; x^n \cdot \dfrac{1}{a} e^{ax} - \dfrac{n}{a} \int x^{n-1} e^{ax} \, dx \; = \; \dfrac{1}{a} x^n e^{a x} - \dfrac{n}{a} \, I_{n-1}$')
                        st.write('Bằng phương pháp truy hồi, ta được')
                        st.write(r'$\qquad \quad \begin{array}{rcl} I_n \; = \; \dfrac{1}{a} x^n e^{a x} - \dfrac{n}{a} \, I_{n-1} &=& \dfrac{1}{a} x^n e^{a x} - \dfrac{n}{a} \cdot \left( \dfrac{1}{a} x^{n-1} e^{a x} - \dfrac{n-1}{a} I_{n-2} \right) \\[9pt] &=& \dfrac{e^{ax}}{a} \, \cdot \, \left[ x^n \, - \, \dfrac{n}{a} x^{n-1} \, + \, \dfrac{n(n-1)}{a} I_{n-2} \right] \\[9pt] &=& \qquad \vdots \\[9pt] &=& \color{Blue} \boxed{\, \dfrac{e^{ax}}{a} \cdot \left[ \sum_{m=0}^{n} \left( -a^{-1} \right)^m \cdot \dfrac{n !}{(n-m)!} \cdot x^{n - m} \right] \;} \end{array}$')

        with st.expander('**:green[Câu 3]**'):
            c1, c2 = st.columns([1.21, 4.11], gap='large')
            with c1:
                st.write("One morning, in Springfield, somewhere in the US, it started snowing at a heavy but constant rate. Homer Simpson had just started his own snowplow business. <br><li> His snowplow started out at 8:00 A.M. At 9:00 A.M. it had gone 2 miles. <br><li> By 10:00 A.M. it had gone 3 miles.", unsafe_allow_html=True)
                st.write("Assuming that the snowplow removes a constant volume of snow per hour, determine the time at which it started snowing")
                _, c, _ = st.columns([1,4,1], gap='medium')
                with c:
                    st.write('')
                    trig_key = f"see_answer_{level}_{topic}_3"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))                
            with c2:
                if see_answer:
                    cleft, cright = st.columns([1, 2], gap='medium')
                    with cleft:
                        st.write("**:green[SOLUTION]**")
                        st.write('')
                        st.write(r"Let $s(t), c, t_0$ respectively be the `speed`, `a constant volumn of snow that the snowplow removed` and the **time elapsed since the snow begin**. Then")
                        st.write(r"$\qquad \qquad \qquad s(t) \; = \dfrac{c}{t}$")
                        img_path = Path(__file__).parent / "assets" / "Vi_TP/hard" / f"pic_03.png"
                        if img_path.exists():
                            st.image(img_path)
                            st.caption('Hình minh họa')
                    with cright:
                        st.write(r"We denote $d(t_1, t_2)$ be the distance covered from $t_1$ to $t_2$; then we have")
                        st.write(r"$\qquad \qquad \qquad \qquad \qquad \qquad \displaystyle d(t_1, t_2) \; = \; \int_{t_1}^{t_2} \dfrac{c}{t} dt \; = \; c \cdot \log \dfrac{t_2}{t_1}$")
                        st.write("`From 8am to 9am, the distance the snowplow have gone is twice from 9:00 to 10:00`, that meant")
                        st.write(r"$\qquad \qquad \qquad \qquad \qquad \begin{array}{rccc} & d(t_0, t_0 + 1) &=& 2 d(t_0 + 1, t_0 + 2) \\[14pt] \Rightarrow & c \cdot \log \left( \dfrac{t_0 + 1}{t_0} \right) &=& 2c \cdot \log \left( \dfrac{t_0 + 2}{t_0 + 1} \right) \\[14pt] \Rightarrow & t &=& \left\lbrace \dfrac{-1 \pm \sqrt{5}}{2} \right\rbrace \end{array}$")
                        st.write(r"since $t_0 > 0$, we recieve $t_0 = \frac{-1 + \sqrt{5}}{2}$")
                        st.success("Hence, Homer started at 𝑡 =0.618 hours after snow started (or about 37.1 minutes); so the snow started at 7:23 am")

        with st.expander('**:green[Câu 4]**'):
            c1, c2 = st.columns([1.21, 4.11], gap='large')
            with c1:
                st.write('Tính')
                st.write('$\\qquad \\displaystyle \\int_0^{\\pi/2} \\dfrac{\\sin^n x}{\\sin^n x + \\cos^n x} dx$')

        with st.expander('**:green[Câu 5]**'):
            c1, c2 = st.columns([1.21, 4.11], gap='large')
            with c1:
                st.write('Tính')
                st.write(r'$\qquad \quad \displaystyle I = \int \tan^n x \, dx$')

elif topic == 'Game theory':
    if level == 'Dễ':
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns([1, 3], gap='large')
            with c1:
                st.write('''
                        Cho một đống đá có $n$ viên, và có 2 người chơi là $A$ và $B$, luật chơi như sau
                        - Mỗi lượt, mỗi người chơi được quyền lấy $1, 2$ hoặc $3$ cục đá từ đống đá đã cho
                        - Người bốc viên đá cuối cùng trong đống sẽ là người chiến thắng
                        - $A$ là người chơi trước

                        Hãy thiết kế chiến lược chơi tối ưu cho $A$
                    ''')

                trig_key = f"see_answer_{level}_{topic}_1"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    with c2:
                        st.write("**:green[SOLUTION]**")
                        cleft, cright, _ = st.columns([5, 3.2, 0.25], gap='medium')
                        with cleft:
                            st.write('''
                                        Bằng cách quan sát quy nạp, ta thấy rằng
                                        - Khi $n = 1,2,3$ thì $A$ sẽ lấy đúng $n$ cục đá và thắng
                                        - Khi $n = 4$ thì dù cho $A$ chỉ bất cứ bao nhiêu cục đá thì $B$ chỉ cần cần lấy hết số đá còn lại 
                                        trong lượt cuối cùng là $B$ thắng
                                        - Khi $n = 5, 6, 7$, thì $A$ phải làm sao để đẩy số đá còn lại là $4$ cục sang lượt của $B$ thì 
                                        $A$ sẽ thắng chung cuộc
                                        - Khi $n = 8$, thì $B$ lại thắng
                                    ''')
                        with cright:
                            st.write('''
                                        Một cách tổng quát
                                        - Khi $n$ chia hết cho $4$ thì người chơi ngay trong lượt đó không thể nào thắng, 
                                        nên $A$ sẽ thua nếu $\\color{Orange} n \\not \\vdots \\; 4$
                                        - Vậy $A$ chỉ thắng khi tổng số đá $n$ không phải bội số của $4$ và chiến lược tối ưu sẽ là lấy đúng
                                        $\\color{blue} n \\text{ mod } 4$ để đưa tổng số đá còn lại thành bội số của $4$ sang lượt $B$
                                    ''')

        with st.expander('**:green[Câu 2]**'):
            c1, c2 = st.columns([1, 3])
            with c1:
                st.write("Hai người chơi lần lượt viết số 1 hoặc 2 lên bảng, bắt đầu từ 0. Người nào làm tổng đạt hoặc vượt quá 21 thì thắng. Tìm chiến lược tối ưu.")

    elif level == 'Trung bình':
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns([1, 3])
            with c1:
                st.write('''
                        Có hai đống đá $(X, Y)$ có lần lượt $n$ và $m$ viên. 
                        - Mỗi lượt, chọn một đống và lấy $1$, $2$ hoặc $3$ viên. 
                        - Người lấy viên cuối cùng thắng. 
                        - Trạng thái $(i, j)$ mô tả số viên còn lại trong hai đống $X, Y$
                        
                        Tìm điều kiện để trạng thái $(n, m)$ là thắng cho người đi trước.
                    ''')

        with st.expander('**:green[Câu 2]**'):
            c1, c2 = st.columns([1, 3])
            with c1:
                st.write("""
                            Đống đá $n$ viên, mỗi lượt được lấy số viên là số nguyên tố $(2, 3, 5, 7, 11, \\ldots)$. 

                            Ai lấy cuối thắng, xác định $n$
                        """)

        with st.expander('**:green[Câu 3]**'):
            c1, c2 = st.columns([1, 3])
            with c1:
                st.write("""
                            Có một hàng $n$ ô, mỗi lượt người chơi chọn $1$ hoặc $2$ ô liền kề còn trống và đánh dấu. 
                            
                            Người không đánh được nữa thua. Phân tích vị trí thắng/thua.
                        """)

    elif level == 'Khó':
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns([1, 3])
            with c1:
                st.write('''
                            Có $k$ đống đá với số viên $a_1, a_2, \\dots, a_k$. 
                            - Mỗi lượt chọn một đống và lấy bất kỳ số viên dương nào. 
                            - Đây là Nim chuẩn. 
                            
                            Chứng minh công thức XOR và giải thích cách chơi tối ưu.
                        ''')

        with st.expander('**:green[Câu 2]**'):
            c1, c2 = st.columns([1, 3])
            with c1:
                st.write('''
                            Một hàng $n$ quân cờ. Mỗi lượt được lấy 1 hoặc 2 quân liền kề, sau đó hàng bị tách thành hai phần độc lập. Tính Grundy number và xác định khi nào vị trí ban đầu là thắng.
                        ''')


elif topic == 'Set theory & Modulo':
    if level == 'Dễ':
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns([7, 1], gap='medium')
            with c1:
                st.write("""
                            Let 
                            - $A$ be the set of all odd integers from $1$ to $2023$ (inclusive) 
                            - $B$ ........................even....................... $2$ to $2024$ (inclusive)

                            We can either take a number $a$ from $A$ or alternative a number $b$ from $B$, in order for the two sets 
                            $A$ and $B$ to have the same average. 
                            
                            What are the values of $a$ and $b$?
                        """)
                options = ["A. (1, 2024)", "B. (1013, 1012)", "C. (2023, 2024)", "D. (2023, 2)", "E. (1, 2)", "F. There are no such a, b", "G. You can take any a, b"]
                columns = st.columns([2,3,3,2,2,4,4])
                for idx, res in enumerate(options):
                    col = columns[idx % 7]
                    with col:
                        st.write(res)
            with c2:
                st.write('')
                st.write('')
                trig_key = f"see_answer_{level}_{topic}_1"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
            if see_answer:
                cleft, cright = st.columns([1, 2], gap='medium')
                with cleft:
                    st.write('**:green[SOLUTION]**')
                    st.write("""
                                Trước hết ta có:
                                - $n_A = n_B = 1012$
                                - $S_A = \\left( 1 + 3 + \\ldots + 2023 \\right) \\, = \\, 1024144$ 
                                - $S_B = \\left( 2 + 4 + \\ldots + 2024 \\right) \\, = \\, 1025156$
                            """)
                    st.write(r"- Trung bình ban đầu: $\begin{cases} \mu_A = 2012 \\ \mu_B = 2013 \end{cases}$.")
                with cright: 
                    st.write('')
                    st.write("Muốn sau khi bỏ $a$ khỏi $A$ và bỏ $b$ khỏi $B$ thì hai trung bình bằng nhau, ta giải:")
                    st.latex(r"""
                                \begin{cases}
                                    \dfrac{S_A - a}{n_A - 1} = \mu_A \\[8pt]
                                    \dfrac{S_B - b}{n_B - 1} = \mu_B
                                \end{cases}
                                    \implies
                                \begin{cases}
                                    a = S_A - 1013 \times 1011 = 1 \\[6pt]
                                    b = S_B - 1012 \times 1011 = 2024
                                \end{cases}
                            """)
                    st.success("Vậy đáp án là **A. (1, 2024)**")

        with st.expander('**:green[Câu 2]**'):
            c1, c2 = st.columns([1.21, 3.9], gap='medium')
            with c1:
                st.write(''' 
                        Let $D(M)$ be the set of all decimal integers that can be created from the digits of $M$. 
                        
                        For example 

                            D(2024) = {
                                2, 0, 4,
                                20, 22, 24, 40, 42,
                                202, 220, 204, 240, 224, 242,
                                2024, 2042, 2240, 2204, 2420, 
                                2402, 4022, 4202, 4220
                              }
                        ''')
                st.write("What is the largest number $M$, such that none of its $D(M)$ number are divisible by $9$")
                trig_key = f"see_answer_{level}_{topic}_2"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                if see_answer:
                    st.write("**:green[SOLUTION]**")
                    cleft, _, cright = st.columns([5.8, 0.3, 5])
                    with cleft:
                        st.write(r"""
                                    A number is divisible by $9$ if and only if the sum of its digits is divisible by $9$.

                                    Consequently, no non-empty sub-multiset of the digits of $M$ may have digit-sum congruent to $0$ modulo $9$.
                                    - The single digits $0$ and $9$ are themselves divisible by $9$, so they are forbidden. 
                                    Thus every digit of $M$ belongs to 
                                    
                                    $\qquad \qquad \qquad \qquad \qquad \quad \color{Blue} S \; = \; \lbrace 1,2,3,4,5,6,7,8 \rbrace$
                                    - It is **:red[impossible to have $9$ or more digits]**. (Any multiset of $9$ integers from $S$ 
                                    possesses a non-empty submultiset whose sum is divisible by $9$. This can be verified by exhaustive 
                                    search / dynamic programming on the possible subset-sum sets modulo $9$; once the set of attainable 
                                    non-zero residues reaches all of $S$, no further digit can be added.)
                                    
                                    Hence the longest possible $M$ has exactly $8$ digits.

                                    Among all $8$-digit numbers whose digits lie in $S$ and that satisfy the subset-sum condition, the numerically largest candidate is 
                                    
                                    $\qquad \qquad \qquad \qquad \qquad M = 88888888.$
                                """)
                    with cright:
                        st.write(r"""
                                    It remains only to check that this particular number works. All of its digits are $8$. 

                                    The sum of any $k$ of them ($1\le k\le 8$) is $8k$, since 
                                    
                                    $\qquad \qquad \qquad \qquad \qquad \gcd(8,9)=1$, 
                                    
                                    we have 
                                    
                                    $\qquad \qquad \quad 8k\equiv 0\pmod{9}$ iff $k\equiv 0\pmod{9}$. 

                                    For $k=1,\dots,8$ this never occurs. Therefore, **:blue[no element of $D(88888888)$ is divisible by $9$]**.

                                    No larger $8$-digit number with the allowed digits exists, and no number with more than $8$ digits is admissible.

                                    Consequently,
                                    
                                    $\qquad \qquad \qquad \qquad  \color{Blue} \boxed{M \; = \; 88888888}$ 
                                    
                                    is the :blue[unique largest solution].
                                """)

        with st.expander('**:green[Câu 3 (Permutations)]**'):
            c1, c2 = st.columns([1.1, 2.88], gap='medium')
            with c1:
                st.write("""
                            How many 8-digit positive integers satisfy the following two conditions 
                            1. It consists of exactly 2 digits for each 1, 2, 3 and 4 
                            2. Any two adjacent digits in it must be different

                            Example
                            - **:blue[14123432]** is valid
                            - **:red[12344321]** is invalid
                        """, unsafe_allow_html=True)
                _, c, _ = st.columns([1.21, 2, 1])
                with c:
                    trig_key = f"see_answer_{level}_{topic}_3"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                if see_answer:
                    st.write("**:green[SOLUTION]**")
                    cleft, _, cright = st.columns([5, 0.3, 6])
                    with cleft:
                        st.write(r"""
                                Let 
                                - $\Lambda = \lbrace 1,2,3,4 \rbrace$  
                                - $\Omega$ is all permutations of the multiset (each element from $\Lambda$ with freq = 2), and
                                - $A_k$ is the event that two $k$'s are adjacent for $k \in \Lambda$, then we need to find the number of elements in
                                """)
                        st.write(r"$\qquad \qquad \qquad \Big\vert \Omega \backslash \left( A_1 \cup A_2 \cup A_3 \cup A_4 \right) \Big\vert$")
                        st.write("because we want permutations where none of the pairs are adjacent.")
                        st.write("Firstly, we have known")
                        st.write(r"$\quad \Big\vert \Omega \backslash \left( A_1 \cup A_2 \cup A_3 \cup A_4 \right) \Big\vert = \sum_{S \subset \Lambda } (-1)^{ \vert S \vert } \cdot N_p (S)$")
                        st.write(r"""
                                where,
                                - $N_p(S)$ is the number of permutations where all $\left( A_k \right)_{k \in S}$ occurs mutually.
                                - $\vert S \vert$ is the number of elements in $S$, and this will take values from 0 to 4.
                                """)
                    with cright:
                        st.write("Next, we have")
                        st.latex(r" N_p(S) \, = \, \dfrac{(8 - \vert S \vert)!}{ 2^{4 - \vert S \vert } } ")
                        st.write(r"""
                                with the noting that
                                - $(8 - \vert S \vert)$ is the length of the number that having mutual $A_k$ occurs where $k$ in $S$
                                - $4 - \vert S \vert$ is the remained pairs of digits in $S$ 
                                """)
                        st.write("Therefore,")
                        st.write(r"$\qquad \begin{array}{ccl} \Big\vert \Omega \backslash \left( \bigcup_{k =1}^{4} A_k \right) \Big\vert &=& \displaystyle \sum_{\vert S \vert =0}^4 (-1)^{\vert S \vert} \cdot \binom{4}{\vert S \vert} \cdot \frac{(8 - \vert S \vert)!}{2^{4 - \vert S \vert}} \\ \\ &=& \dfrac{8!}{2^4} \, - \, 4\cdot \dfrac{7!}{2^3} \, + \, 6\cdot\dfrac{6!}{2^2} \, - \, 4 \cdot \dfrac{5!}{2} \, + \, 4! \\[9pt] &=& 864 \end{array}$")
                        st.write(r"where the term $\binom{4}{|S|}$ meant the number of possible combination of $S$ in $\Lambda$. ")
                        st.write(r"Therefore, we have $\boxed{864}$ possible numbers satisfies these conditions.")

        with st.expander('**:green[Câu 4]**'):
            c1, c2 = st.columns([1, 5], gap='medium')
            with c1:
                st.write(''' 
                            Tìm số tự nhiên $n$ sao cho 
                            - $n$ chia $3$ dư $2$
                            - $n$ chia $4$ dư $3$
                            - etc
                            - $n$ chia $10$ dư $9$
                        ''')
                trig_key = f"see_answer_{level}_{topic}_4"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    with c2:
                        cleft, cright = st.columns([2, 3], gap='medium')
                        with cleft:
                            st.write('''
                                        **:green[SOLUTION]**

                                        Một cách tổng quát, từ các giả thiết đã cho ta có:

                                        $\\qquad \\qquad \\qquad n \\;$ chia $k$ dư $k-1 \\qquad \\forall k = \\overline{3, \\cdots, 10}$ 

                                        Nói cách khác,

                                        $\\qquad \\qquad \\qquad \\qquad (n + 1) \\; \\vdots \\; k \\qquad \\forall k = \\overline{3, \\cdots, 10}$
                                    ''')
                        with cright:
                            st.write('')
                            st.write('Như vậy $(n+1)$ phải là BCNN của tất cả các số $3, 4, \\ldots, 10$, hay')
                            st.write('$\\qquad \\qquad \\qquad \\qquad \\qquad n+1 = 9 \\cdot 8 \\cdot 7 \\cdot 5 = 2520$')
                            st.write('Do đó,')
                            st.write('$\\qquad \\qquad \\qquad \\qquad \\qquad \\qquad \\qquad \\qquad \\boxed{n = 2519}$')

    elif level == 'Trung bình':
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns([1.21, 4.11])
            with c1:
                st.write('Tìm $x \\in \\mathbb{Z}$ sao cho')
                st.latex('23 x \\, = \\, 5 \\qquad (\\text{mod } 17)')
                _, c, _ = st.columns([1.21, 2, 1])
                with c:
                    trig_key = f"see_answer_{level}_{topic}_1"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                if see_answer:
                    cleft, cright = st.columns([2, 3.2], gap='medium')
                    with cleft:
                        st.write("**:green[SOLUTION]**")
                        st.write("**:blue[B1. Đơn giản hóa phương trình modulo]**")
                        st.write("Ta có:")
                        st.write(r"$\qquad \qquad \qquad 23 \equiv 6 \pmod{17}$,")
                        st.write("vì $23-17=6$, nên PT đã cho tương đương với:")
                        st.write(r"$\qquad \qquad \qquad 6x \equiv 5 \pmod{17}$")
                    with cright:
                        st.write("**:blue[B2. Xác định nghịch đảo của $6$ trong modulo $17$]**")
                        st.write(r"$\qquad \qquad \qquad 6 \cdot 3 \; = \; 18 \; \equiv \; 1 \;\; \pmod{17} \quad \Rightarrow \quad \boxed{\, 6^{-1} \; \equiv \; 3 \;\; \pmod{17} \,}$")
                        st.write("**:blue[B3. Kết luận]**")
                        st.write(r"$\qquad \qquad \qquad \quad 6x \equiv 5 \pmod{17} \quad \Rightarrow \;\; \boxed{x \, \equiv \, 5\cdot6^{-1} \, \equiv \, 15 \pmod{17}}$")
                        st.write(r'Do đó tập nghiệm của PT này là :')
                        st.write(r"$\qquad \qquad \qquad \qquad \big\lbrace \ldots, \, -2, \, 15, \,32, \ldots, \big\rbrace \, = \, \boxed{\big\lbrace 15 + 17k | \; k \in \mathbb{Z} \big\rbrace }$")

        with st.expander('**:green[Câu 2]**'):
            c1, c2 = st.columns([1, 4], gap='large')
            with c1:
                st.write('Tìm số các ước số chẵn của 20 triệu')
                _, c, _ = st.columns([1, 2.38, 1])
                with c:
                    trig_key = f"see_answer_{level}_{topic}_2"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                if see_answer:
                    st.write("**:green[SOLUTION]**")
                    cleft, _, cright, _ = st.columns([2.5, 0.2, 3, 0.2], gap='medium')
                    with cleft:
                        st.write("Ta có:")
                        st.write(r"$\qquad \qquad 20\,000\,000 = 2 \cdot 10^7 = 2 \cdot (2\cdot 5)^7 = 2^8 \cdot 5^7$")
                        st.write(r"Mọi ước số của \(20\,000\,000\) đều có dạng $(2^x \cdot 5^y)$, trong đó:")
                        st.write(r"$\qquad \qquad x \in \{0,1,2,\ldots,8\}, \quad y \in \{0,1,2,\ldots,7\}.$")
                        st.write("Do đó, tổng số ước là:")
                        st.write(r"$\qquad \qquad \qquad \quad (8+1)(7+1) = 9 \cdot 8 = 72.$")

                    with cright:
                        st.write("Trong các ước trên:")
                        st.write(r"- Các ước **lẻ** chính là những ước có $x = 0$, tức là các số dạng $5^y$ với.")
                        st.write(r"$\qquad \qquad \qquad \qquad \qquad \quad y \; = \; 0,1,\ldots,7$")
                        st.write(r"$\quad$ do đó, có đúng $8$ **:red[ước số lẻ]**.")
                        st.write("- Vì vậy, số các **:green[ước số chẵn]** là:")
                        st.write(r"$\qquad \qquad \qquad \qquad \qquad \quad \boxed{72 \, - \, 8 \; = \; 64}$")

elif topic == 'Giải tích phức':
    if level == 'Dễ':
        with st.expander('**:green[Câu 1]**'):
            c1, c2 = st.columns([1, 4.11], gap='medium')
            with c1:
                st.write('Tìm $z \\in \\mathbb{C}$ thỏa')
                st.write('$\\qquad \\qquad \\left \\vert z - i \\right \\vert \\; = \\; \\left| z (1 + i) \\right|$')
                trig_key = f"see_answer_{level}_{topic}_1"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    st.write('**:green[SOLUTION]**')
                    st.write('Đặt')
                    st.write('$\\qquad \\qquad \\boxed{z = x + iy}$')
                    with c2:
                        st.write('được biểu diễn bởi điểm $M(x, y)$ trong mặt phẳng $Oxy$, khi đó')
                        st.write('$\\qquad \\qquad \\qquad \\qquad \\quad \\begin{array}{clllll} |z-i| &=& |x + (y-1) i| &=& x^2 + (y-1)^2 \\\\ \\\\ |z(i+1)| &=& |(x-y) + (x+y)i| &=& (x-y)^2 + (x+y)^2 \\end{array}$')
                        st.write('Như vậy, $M$ là tập hợp những điểm thỏa mãn')
                        st.write('$\\qquad \\qquad \\qquad \\begin{array}{rclllll} & x^2 \\, + \\, (y-1)^2 &=& (x-y)^2 \\, + \\, (x + y)^2 & \\; \\Leftrightarrow  \\; & \\color{Blue} \\boxed{ x^2 + y^2 + 2y - 1 \\, = \\, 0} \\end{array}$')
                        st.success('Do đó, $z$ là tập hợp những điểm $M$ thuộc đường tròn tâm $I(0, -1)$, bán kính $\\sqrt{2}$.')

        with st.expander('**:green[Câu 2]**'):
            c1, c2 = st.columns([1, 3])
            with c1:
                st.write('Tìm $z \\in \\mathbb{C}$ thỏa')
                st.write('$\\qquad \\quad \\begin{cases} \\left \\vert z - (2 + i) \\right \\vert = \\sqrt{10} \\\\ \\\\ \\qquad z \\cdot \\overline{z} \\quad = \\quad 25 \\end{cases}$')
                trig_key = f"see_answer_{level}_{topic}_2"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))

                if see_answer:
                    st.write('**:green[SOLUTION]**')
                    st.write('''
                                $\\quad$ Đặt 
                                
                                $\\qquad \\qquad \\qquad z = x + iy$ 
                                
                                với $x, y \\in \\mathbb{R}$
                            ''')
                    with c2:
                        st.write('')
                        st.write('')
                        st.write('')
                        st.write(r'''
                                    Khi đó:

                                    $\qquad \qquad \quad \begin{cases} z \cdot \overline{z} = x^2 + y^2 \\ \\ z - (2+i) = (x-2) + i(y-1) \end{cases} \quad$
                                    $\Longrightarrow \quad \begin{cases} \qquad x^2 + y^2 \quad = \quad 25 \\ \\ \sqrt{(x-2)^2 + (y-1)^2} = \sqrt{10} \end{cases}$
                                    $\Longrightarrow \quad \begin{cases} \quad x^2 + y^2 \quad = \quad 25 \\ \\ \; x^2 + y^2 - 4x - 2y + 5 = 10 \end{cases}$

                                    từ đó, ta được
                                ''')
                        st.write("$\\qquad \\qquad \\qquad \\quad \\quad \\begin{cases} \\; x^2 + y^2 \\; = \\; 25 \\\\ \\\\ \\; 4x + 2y \\; = \\; 20 \\end{cases} \\quad \\Longrightarrow \\quad \\begin{cases} \\; x^2 + y^2 \\; = \\; 25 \\\\ \\\\ \\; y \\; = \\; 10 - 2x \\end{cases} \\quad \\Longrightarrow \\quad \\begin{cases} \\quad y \\; = \\; 10 - 2x \\\\ \\\\ \\; x^2 - 8x + 15 \\, = \\, 0 \\end{cases} \\quad \\Longrightarrow \\quad \\begin{array}{c} (x,y) = (3, 4) \\\\ \\text{hoặc} \\\\ (x,y) = (5, 0) \\end{array}$")
                        st.write('Do đó, $\\boxed{z = 5}$ hoặc $\\boxed{z = 3 + 4i}$')

        with st.expander('**:green[Câu 3]**'):
            c1, c2 = st.columns([1, 3.33], gap='medium')
            with c1:
                st.write('Tính $\\left \\vert z_1 \\right \\vert^3 + \\left \\vert z_2 \\right \\vert^3$, biết rằng $z_1, z_2$ là các nghiệm của')
                st.write('$\\qquad \\qquad \\quad z^2 + 2z + 10 \\, = \\, 0$')
                trig_key = f"see_answer_{level}_{topic}_3"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))

                if see_answer:
                    with c2:
                        st.write('**:green[SOLUTION]**')
                        cleft, cright = st.columns([1, 3], gap='medium')
                        with cleft:
                            st.write('Ta có')
                            st.write('$\\qquad \\qquad \\quad \\Delta \\; = \\; -9$')
                            st.write('nên')
                            st.write('$\\qquad \\qquad z_{1, 2} \\; = \\; -1 \\pm 3i$')
                        with cright:
                            st.write('''
                                        Khi đó,

                                        $\\qquad \\qquad \\qquad \\qquad \\qquad |z_1| \\; = \\; |z_2| \\; = \\; \\sqrt{10}$

                                        như vậy

                                        $\\qquad \\qquad \\qquad \\qquad \\quad \\boxed{|z_1|^3 + |z_2|^3 \\, = \\, 20 \\sqrt{10}}$
                                    ''')

        with st.expander('**:green[Câu 4]**'):
            c1, c2 = st.columns([1, 3], gap='medium')
            with c1:
                st.write('Tìm Im$(z)$ biết rằng')
                st.write('$\\qquad \\quad \\overline{z} \\, = \\, \\left( \\sqrt{2} + i \\right)^2 \\cdot \\left( 1 - i \\sqrt{2} \\right)$')
                trig_key = f"see_answer_{level}_{topic}_4"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    with c2:
                        st.write("**:green[SOLUTION]**")
                        cleft, cright = st.columns([2, 1], gap='medium')
                        with cleft:
                            st.write('Ta có')
                            st.write(r'$\qquad \qquad \qquad \left( \sqrt{2} + i \right)^2 \, = \, (2 + i^2) + 2i\sqrt{2} \, = \, 1 + 2i\sqrt{2}$')
                            st.write('suy ra')
                            st.write(r'$\qquad \qquad \overline{z} \, = \, \left( 1 + 2i\sqrt{2} \right) \left( 1 - i\sqrt{2} \right) \, = \, 1 - i\sqrt{2} + 2i\sqrt{2} + 4 \, = \, 5 + i\sqrt{2}$')
                        with cright:
                            st.write('Bằng định nghĩa số phức liên hợp, ta được')
                            st.write(r'$\qquad \qquad z \; = \; 5 - i\sqrt{2}$')
                            st.write(r'Do đó, phần ảo Im$(z) = -\sqrt{2}$')

        with st.expander('**:green[Câu 5]**'):
            c1, c2 = st.columns([1, 3])
            with c1:
                st.write('Tính $\\left \\vert \\overline{z} + i z \\right \\vert$ biết rằng')
                st.write('$\\qquad \\qquad \\overline{z} \\, = \\, \\dfrac{\\left( 1 - i \\sqrt{3} \\right)^3}{1 - i}$')
                trig_key = f"see_answer_{level}_{topic}_5"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    with c2:
                        st.write("**:green[SOLUTION]**")
                        cleft, cright = st.columns(2, gap='medium')
                        with cleft:
                            st.write('Dễ thấy rằng')
                            st.write(r'$\qquad \begin{array}{rcl} \left( 1 - i \sqrt{3} \right)^3 &=& 1 - 3i \sqrt{3} + 3 \cdot (i \sqrt{3})^2 - (i \sqrt{3})^3 \\[6pt] &=& 1 - 3i \sqrt{3} - 9 + 3i\sqrt{3} \\[6pt] &=& -8 \end{array}$')
                            st.write('suy ra')
                            st.write(r'$\qquad \qquad \overline{z} \, = \, \dfrac{-8}{1 - i} \, = \, \dfrac{-8 \cdot (1 + i)}{1 - i^2} \; = \; -4 - 4i$')
                        with cright:
                            st.write('Do đó')
                            st.write(r'$\qquad \qquad \qquad \quad z = -4 + 4i$')
                            st.write('và')
                            st.write(r'$\qquad \qquad \qquad \overline{z} + iz \; = \; -8 - 8i$')
                            st.write('Như vậy')
                            st.write(r'$\qquad \qquad \qquad \boxed{\color{Green} \Big\vert \overline{z} + i z \Big\vert = 8 \sqrt{2}}$')

    elif level == 'Trung bình':
        with st.expander("**:green[Câu 1 (hàm giải tích - Holomorphic function)]**"):
            c1, c2 = st.columns([1.21, 2.88], gap='small')
            with c1:
                st.write('Cho hàm số')
                st.write(r'$\qquad \qquad f(z) = x^2-y^2 + 2ixy + 3x + 3iy$')
                st.write('với $z = x + iy$')
                st.write('CMR $f$ là hàm chỉnh hình (Holomorphic function)')
                trig_key = f"see_answer_{level}_{topic}_1"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    with c2:
                        st.write('**:green[SOLUTION]**')
                        cleft, cright = st.columns([2.38, 2.88], gap='medium')
                        with cleft:
                            st.write('**Reminder**. Mọi hàm số')
                            st.write(r'$\qquad \qquad \qquad \quad f(x, y) \, := \, u(x, y) + i v(x, y)$')
                            st.write('được gọi là :blue[giải tích được, hay hàm chỉnh hình (holomorphic function)] nếu nó thỏa :green[phương trình Cauchy–Riemann]')
                            st.write(r'$\qquad \quad \qquad \qquad \quad \quad \color{Green} \begin{cases} u_x \; = \; v_y \\[5pt] u_y \; = - v_x \end{cases}$')
                        with cright:
                            st.write('Trở lại bài toán, với')
                            st.write(r'$\qquad \qquad \quad u(x, y) = (x^2 - y^2 + 3x) \;$ và $\; v(x, y) = 2xy + 3y$')
                            st.write('Khi đó')
                            st.write(r'$\qquad \diamond \; u_x(x, y) = 2x + 3 \;$ và $\; u_y(x, y) = -2y$')
                            st.write(r'$\qquad \diamond \; v_x(x, y) = 2y \;$ và $\; v_y(x, y) = 2x + 3$')
                            st.write('Do đó $f$ là hàm chỉnh hình')

        with st.expander("**:green[Câu 2 (Định lý thặng dư - Residual theorem)]**"):
            c1, c2 = st.columns([1.4, 5], gap='medium')
            with c1:
                st.write('Tính:')
                st.write(r"$\qquad \displaystyle I \, = \, \int_{-\infty}^{\infty} \dfrac{\cos x}{x^2 + 1} dx$")
                trig_key = f"see_answer_{level}_{topic}_2"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    st.write('**:blue[Reminder 1. Công thức Euller:]**')
                    st.write(r'$\qquad e^{iz} \, = \, \cos z + i \sin z$')
                    img_path = Path(__file__).parent / "assets" / "complex/medium" / f"pic_03.png"
                    if img_path.exists():
                        st.image(img_path)
                    with c2:
                        st.write("**:green[SOLUTION]**")
                        cleft, cmid, cright = st.columns([1, 0.8, 1], gap='medium')
                        with cleft:
                            st.write(r'''
                                        **:blue[Reminder 2. Residual Theorem:]** Cho $f(z)$ là :orange[hàm giải tích] trên miền đơn liên $D$, 
                                        ngoại trừ hữu hạn điểm kỳ dị cô lập $z_1, \ldots, z_n$

                                        Giả sử $C$ là một đường cong kín, đơn, định hướng dương (ngược chiều kim đồng hồ), nằm trong $D$ và 
                                        không đi qua các điểm kỳ dị.

                                        Khi đó:

                                        $\qquad \quad \boxed{ \oint_C f(z)\,dz = 2\pi i\sum_{k=1}^{n} \operatorname{Res}(f,z_k)}$

                                        trong đó:
                                        - nếu $z_0$ là điểm cực đơn (simple pole) thì

                                        $\qquad \qquad \boxed{ \operatorname{Res}(f,z_0) = \lim_{z\to z_0}(z-z_0)f(z)}$
                                    ''')
                        with cmid:
                            st.write('Trở lại bài toán này, đầu tiên ta có:')
                            st.write(r'$\qquad \displaystyle \int_{\mathbb{R}} \dfrac{\cos x}{x^2 + 1} dx = \int_{\mathbb{R}} \dfrac{e^{iz}}{1 + z^2} dz$')
                            st.write('thật vậy,')
                            st.write(r'$\qquad \qquad \; \displaystyle \int_{\mathbb{R}} \dfrac{\sin z}{1+z^2} \, = \, 0$')
                            st.write('vì hàm dưới dấu tích phân là :red[hàm lẻ (odd function)] nên tích phân bị triệt tiêu trên miền đối xứng.')
                            st.write('Để áp dụng **Định lý thặng dư**, ta đặt')
                            st.write(r'$\qquad \qquad f(z) = \dfrac{e^{iz}}{1 + z^2}$')
                        with cright:
                            st.write(r'$\quad$ Dễ thấy rằng $f$ có $2$ điểm kỳ dị $z_1 = i$ và $z_2 = -i$')
                            st.write(r'- Tại $z_1 = i$, ta có:')
                            st.write(r'$\qquad \qquad \begin{array}{rcl} \operatorname{Res}(f, i) &=& \displaystyle \lim_{z\to i}(z-i)f(z) \\[5pt] &=&  \displaystyle \lim_{z\to i} \dfrac{e^{iz}}{z + i} \; = \; \dfrac{e^{-1}}{2i} \end{array}$')
                            st.write(r'- Với $z_2 = -i$, thì $z_2$ **không nằm trong nửa đường tròn phía trên mặt phẳng phức**, do đó **không được tính vào tổng residue**')
                            st.write(r'$\quad$ Như vậy,')
                            st.write(r'$\qquad \qquad \qquad \boxed{I \; = \; 2 \pi i \cdot \operatorname{Res}(f, i) \; = \; \dfrac{\pi}{e}}$')

        with st.expander('**:green[Câu 3]**'):
            c1, c2 = st.columns([1.21, 2.44], gap='medium')
            with c1:
                st.write('Tính:')
                st.write(r'$\qquad \qquad \qquad \qquad \displaystyle \int_0^{\infty} \dfrac{1}{(x^2 + 4)(x^2 + 1)^2} dx$')
                trig_key = f"see_answer_{level}_{topic}_3"
                see_answer = st.button("Xem lời giải", key=hash(trig_key))
                if see_answer:
                    st.write(r'**:blue[Reminder]**. Tính Residue với trường hợp điểm cực bậc cao (chẳng hạn $z_0$ bậc $m \geq 2$)')
                    st.latex(r'\color{Blue} \boxed{\operatorname{Res}(f,z_0) = \frac{1}{(m-1)!} \lim_{z\to z_0} \frac{d^{m-1}}{dz^{m-1}} \left[(z-z_0)^m f(z)\right]}')
                    with c2:
                        cleft, cright = st.columns([1.2, 2], gap='medium')
                        with cleft:
                            st.write("**:green[SOLUTION]**")
                            st.write('Xét hàm số')
                            st.write(r'$\qquad \qquad f(z) = \dfrac{1}{(z^{2}+1)^{2}(z^{2}+4)}$')
                            st.write(r'''
                                        có các điểm kỳ dị:
                                        - $z_1 = i \;$ (bậc $2$)
                                        - $z_2 = 2i \,$ (bậc $2$)
                                        - $z_3 = -i \,$ và $\, z_4 = -2i$ : nhưng $2$ điểm này nằm ở nửa mặt phẳng dưới (kệ mẹ nó).

                                        Áp dụng định lý thặng dư:
                                    ''')
                            st.write(r'$\qquad \quad I = 2\pi i \Bigl( \operatorname{Res}(f,i) + \operatorname{Res}(f,2i) \Bigr).$')
                        with cright:
                            st.write('- Thặng dư tại cực đơn $z=2i$,')
                            st.write(r'$\qquad \displaystyle \qquad \operatorname{Res}(f,2i) = \lim_{z\to 2i}(z-2i)f(z) = \lim_{z\to 2i} \frac{1}{(z+2i)\cdot(z^2+1)^2} = \frac{1}{36i}$')
                            st.write(r'- Thặng dư cực bậc $m=2$ tại $z=i$, áp dụng công thức')
                            st.write(r'$\qquad \qquad \displaystyle \operatorname{Res}(f,i) \, = \, \lim_{z\to i} \dfrac{d}{dz} \left( (z-i)^2 f(z) \right) \, = \, \lim_{z\to i} \dfrac{d}{dz} \frac{1}{(z+i)^{2}(z^{2}+4)}$')
                            st.write(r'đặt $g(z) = \tfrac{1}{(z+i)^{2}(z^{2}+4)}$,')
                            st.write(r"$\qquad \qquad \quad \Rightarrow \; \displaystyle g'(z) \, = \, -\frac{2(z+i)(z^{2}+4) + (z+i)^{2}\cdot 2z}{(z+i)^{4}(z^{2}+4)^{2}},$")
                            st.write('Thay $z = i$, ta được')
                            st.write(r"$\qquad \qquad \qquad \qquad \qquad \operatorname{Res}(f,i) \, = \, g'(i) = \dfrac{-5}{36i}$")
                            st.write('Do đó,')
                            st.write(r"$\qquad \displaystyle \boxed{I = 2\pi i \Bigl( \operatorname{Res}(f,i) + \operatorname{Res}(f,2i) \Bigr) = 2\pi i \cdot \left( \frac{1}{36i} + \dfrac{-5}{36i} \right) = \dfrac{-2\pi}{9} }$")

        with st.expander('**:green[Câu 4]**'):
            c1, c2 = st.columns([1, 3])
            with c1:
                st.write('Tìm giá trị $n \\in \\mathbb{N}$ nhỏ nhất để')
                st.latex('\\left( \\dfrac{\\sqrt{3} + i }{ \\sqrt{3} - i} \\right)^n = 1')

    elif level == 'Khó':
        with st.expander('**:green[Câu 1 (Laurent series)]**'):
            c1, c2 = st.columns([1, 4])
            with c1:
                st.write('Khai triển Laurent của')
                st.write('$\\qquad \\qquad f(z) \\; = \\; \\dfrac{z}{1 + z^2}$')
                st.write('xung quanh $z_0 = i$')
                st.write('Tính hệ số tại $(z- z_0)^{-1}$')
                _, c, _ = st.columns([1,4,1], gap='medium')
                with c:
                    st.write('')
                    trig_key = f"see_answer_{level}_{topic}_1"
                    see_answer = st.button("Xem lời giải", key=hash(trig_key))
            with c2:
                if see_answer:
                    cleft, _, cright = st.columns([5.5, 0.1, 6], gap='medium')
                    with cleft:
                        st.write(r"""
                                    **:blue[Reminder]**

                                    The Laurent series for a complex function $f(z)$ about an arbitrary point $c$ is given by

                                    $\qquad \qquad \qquad \displaystyle f(z) \; = \; \sum_{n= -\infty}^{\infty} a_n \, (z - c)^n$

                                    where the coefficients $a_n$ are defined by a contour integral that generalizes 
                                    Cauchy's integral formula:

                                    $\qquad \qquad \quad \displaystyle a_n \; = \; \dfrac{1}{2\pi i} \, \oint_{\gamma} \, \dfrac{f(z)}{(z-c)^{n+1}} \, dz$

                                    The path of integration $\gamma$ is counterclockwise around a Jordan curve enclosing $c$ and 
                                    lying in an annulus $A$ in which $f(z)$ is holomorphic (analytic)

                                    **:green[SOLUTION]**

                                    Phân tích thành phân thức đơn giản:

                                    $\qquad \displaystyle f(z) = \dfrac{z}{(z-i)(z+i)} = \dfrac{1}{2}\left(\dfrac{1}{z-i} + \dfrac{1}{z+i}\right)$

                                    Đặt $w = z - i$, khi đó $z + i = w + 2i$. 
                                    
                                    - Với $0 < |w| < 2$:

                                    $\qquad \displaystyle \dfrac{1}{z+i} = \dfrac{1}{2i}\cdot\dfrac{1}{1 + \frac{w}{2i}} = \sum_{n=0}^{\infty} \dfrac{(-1)^n}{(2i)^{n+1}}\, w^n = -\sum_{n=0}^{\infty} \left(\dfrac{i}{2}\right)^{n+1} w^n$

                                    Vậy

                                    $\qquad \displaystyle f(z) = \dfrac{1}{2(z-i)} - \dfrac{1}{2}\sum_{n=0}^{\infty} \left(\dfrac{i}{2}\right)^{n+1} (z-i)^n, \quad 0 < |z-i| < 2$

                                    Tức là $\boxed{a_{-1} = \dfrac{1}{2}}$, và $a_n = -\dfrac{i^{n+1}}{2^{n+2}}$ với $n \ge 0$.                                    
                                """)
                    with cright:
                        st.write(r"""
                                    Khai triển bắt đầu bằng:

                                    $\qquad \displaystyle f(z) = \dfrac{1}{2(z-i)} - \dfrac{i}{4} + \dfrac{1}{8}(z-i) + \cdots$

                                    $z_0 = i$ là cực điểm đơn với $\text{Res}_{z=i} f = \dfrac12$.

                                    - Với $|z - i| > 2$. Khi đó $\left|\dfrac{2i}{w}\right| < 1$, nên

                                    $\qquad \displaystyle \dfrac{1}{z+i} = \dfrac{1}{w + 2i} = \dfrac{1}{w}\cdot\dfrac{1}{1 + \frac{2i}{w}} = \sum_{n=0}^{\infty} \dfrac{(-2i)^n}{w^{n+1}}$

                                    Thay vào phân tích ở trên:

                                    $\qquad \displaystyle f(z) = \dfrac{1}{2w} + \dfrac{1}{2}\sum_{n=0}^{\infty} \dfrac{(-2i)^n}{w^{n+1}}$

                                    Số hạng $n = 0$ của tổng cho thêm $\dfrac{1}{2w}$, cộng với $\dfrac{1}{2w}$ ở đầu ta được $\dfrac{1}{w}$. 
                                    
                                    Vậy

                                    $\qquad \displaystyle f(z) = \dfrac{1}{z-i} + \dfrac{1}{2}\sum_{n=1}^{\infty} \dfrac{(-2i)^n}{(z-i)^{n+1}}, \quad |z-i| > 2$

                                    Khai triển bắt đầu bằng:

                                    $\qquad \displaystyle f(z) = \dfrac{1}{z-i} - \dfrac{i}{(z-i)^2} - \dfrac{2}{(z-i)^3} + \cdots$

                                    Ở miền này, khai triển chỉ có các lũy thừa âm của $(z-i)$, tức $a_n = 0 \quad \forall n \ge 0$.

                                    Do đó 
                                    
                                    $\qquad \qquad \qquad \boxed{\, a_{-1} \; = \; \text{Res}_{z\,= \,i} f \, + \text{Res}_{z\,= \, -i} f \, \; = \; 1 \,}$
                                """)

        with st.expander('**:green[Câu 2]**'):
            c1, c2 = st.columns([1, 4])
            with c1:
                st.write('Khai triển Laurent của')
                st.write('$\\qquad \\quad f(z) \\; = \\; \\dfrac{z + 1}{z^3 (1 + z^2)}$')
                st.write('trên miền')
                st.write('$\\qquad \\; \\lbrace z \\in \\mathbb{C} \\, : \\; 0 < \\vert z \\vert < 1 \\rbrace$')