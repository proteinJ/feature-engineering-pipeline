"""공통 설정: 시드, 경로, 그림 저장 함수."""
import matplotlib

matplotlib.use("Agg")  # 창을 띄우지 않고 파일로만 저장
import matplotlib.pyplot as plt

SEED = 42
DATA_PATH = "data/train.csv"
FIG_DIR = "figures"
RESULT_DIR = "results"

plt.rcParams["font.family"] = "AppleGothic"  # macOS 한글 폰트
plt.rcParams["axes.unicode_minus"] = False


def save_fig(name):
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/{name}.png", dpi=130)
    plt.close("all")
