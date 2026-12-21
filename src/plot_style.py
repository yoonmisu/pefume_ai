"""그래프 공통 스타일: 연한 분홍 계열. 모든 노트북 그래프가 같은 색과 글꼴을 쓰도록 한 곳에 모은다."""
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
PINK_CMAP = LinearSegmentedColormap.from_list("pink_seq", ["#FFF5F8", "#F7C6D6", "#E07A9B", "#B23A63"])


def apply_style():
    """한글 글꼴(맥·윈도·리눅스 순서)과 분홍 테마를 matplotlib 기본값으로 설정한다."""
    for f in ["AppleGothic", "Malgun Gothic", "Noto Sans CJK JP", "Noto Sans CJK KR"]:
        if any(x.name == f for x in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = f
            break
    plt.rcParams.update({
        "axes.unicode_minus": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT,
        "axes.titlecolor": TEXT,
        "axes.titleweight": "bold",
        "axes.titlesize": 12,
        "axes.titlepad": 12,
        "axes.labelsize": 10,
        "axes.spines.top": False,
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
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    })
