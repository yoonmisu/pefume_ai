"""[그래프 꾸미기] 모든 노트북 그래프가 같은 색(연한 분홍)과 같은 한글 글꼴을 쓰도록 한 곳에 모은 파일.

계산이나 모델과는 상관없고, 그림 모양만 정한다.
노트북에서 apply_style()을 한 번 부르면 그 뒤 그리는 그래프가 모두 이 스타일이 된다.
"""
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

# 색 (두 계열을 같이 쓸 때는 ROSE + PINK: 색각 이상에서도 구분되는 조합으로 확인함)
PINK = "#F2A0BC"        # 기본 막대 (연한 분홍)
PINK_LINE = "#EE8FAF"   # 두 번째 선
ROSE = "#C2456F"        # 강조 (최종 모델, 첫 번째 선)
MUTED = "#DCCDD3"       # 기준선 (분홍빛 회색)
TEXT = "#4A3B40"        # 글자
GRID = "#F3E4EA"        # 격자·보조선
# 연한 분홍 → 진한 분홍으로 이어지는 색 띠 (혼동행렬처럼 값이 클수록 진하게 칠할 때 씀)
PINK_CMAP = LinearSegmentedColormap.from_list("pink_seq", ["#FFF5F8", "#F7C6D6", "#E07A9B", "#B23A63"])


def apply_style():
    """한글 글꼴과 분홍 테마를 그래프 기본값으로 설정한다.

    글꼴은 맥(AppleGothic) → 윈도(Malgun Gothic) → 리눅스(Noto Sans CJK) 순서로 찾아서
    컴퓨터에 있는 것 하나를 쓴다. 한글 글꼴을 안 정하면 그래프의 한글이 네모(□)로 깨진다.
    """
    for f in ["AppleGothic", "Malgun Gothic", "Noto Sans CJK JP", "Noto Sans CJK KR"]:
        if any(x.name == f for x in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = f
            break
    # 아래는 그래프 배경·글자색·격자·선 굵기 같은 세부 모양 설정이다
    plt.rcParams.update({
        "axes.unicode_minus": False,   # 한글 글꼴에서 마이너스(-) 기호가 깨지지 않게
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT,
        "axes.titlecolor": TEXT,
        "axes.titleweight": "bold",
        "axes.titlesize": 12,
        "axes.titlepad": 12,
        "axes.labelsize": 10,
        "axes.spines.top": False,      # 위·오른쪽 테두리 선은 없앤다
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": TEXT,
        "ytick.color": TEXT,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "text.color": TEXT,
        "lines.linewidth": 2,
        "lines.markersize": 7,
        "savefig.bbox": "tight",       # 그림을 저장할 때 가장자리 빈 공간을 잘라 낸다
        "savefig.facecolor": "white",
    })
