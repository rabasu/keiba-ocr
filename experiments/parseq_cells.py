# 使い方: TRIM=4 POST=1 python experiments/parseq_cells.py <見開き画像> right|left <正解CSV>
# 要: pip install ndlocr-lite（依存一式）と ndl-lab/ndlocr-lite の clone（モデル・文字リスト）。
# TRIM: 行画像の上下を削るpx数（罫線の誤読対策）。POST=1: 性・毛色を閉じた語彙に寄せる。
"""既存のセル切り出し（keiba-ocr src.segment）の行画像を NDLOCR-Lite の PARSeq で読み、
正解データと項目別に比較する実験。API不要。"""
import sys, csv
from pathlib import Path
import os
REPO = Path(__file__).resolve().parents[1]
# ndl-lab/ndlocr-lite の src（モデルと文字リストを含む）
NDL = Path(os.environ.get('NDLOCR_SRC', '/home/user/ndl-lab/ndlocr-lite/src'))
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(NDL))
import cv2, yaml
from src import segment
from src.prompts import build_cell_layout
from tools.eval_csv import normalize
from parseq import PARSEQ

charlist = list(yaml.safe_load(open(NDL/'config/NDLmoji.yaml', encoding='utf-8'))['model']['charset_train'])
rec = PARSEQ(str(NDL/'model/parseq-ndl-24x256-30-tiny-499epoch-261124.onnx'), charlist)

import os
TRIM=int(os.environ.get('TRIM','0'))
def trim(l):
    h,w=l.shape[:2]
    if TRIM and h>2*TRIM+8: l=l[TRIM:h-TRIM]
    return l
VOCAB={'sei':['牡','牝','騸'],'keiro':['鹿','栗','青','黒鹿','栃栗','芦','白','青鹿','栗粕','鹿粕']}
CONF={'北':'牝','壮':'牡','牧':'牝'}
def post(t,k):
    if not os.environ.get('POST'): return t
    t=t.strip().strip('{}[]\\|')
    if k=='sei':
        t=''.join(CONF.get(c,c) for c in t)
        for v in VOCAB['sei']:
            if v in t: return v
    if k=='keiro':
        for v in sorted(VOCAB['keiro'],key=len,reverse=True):
            if v in t: return v
    return t
def read_page(img_path, side):
    spread = cv2.imread(str(img_path))
    right, left = segment.split_spread(spread)
    page = right if side == 'right' else left
    hb = (0.14, 0.22)
    cols = segment.segment_page(page, header_band_frac=hb)
    layout = build_cell_layout()
    grid = segment.build_row_grid(cols, len(layout), header_band_frac=hb)
    out = []
    for i, col in enumerate(cols):
        row = {}
        for c, cl in zip(segment.crop_cells(col, grid[i]), layout):
            lines = segment.split_cell_lines(c, max_lines=cl['max_lines'])
            row[cl['keys'][0]] = '／'.join(post(rec.read(trim(l)), cl['keys'][0]) for l in lines)
        out.append(row)
    return out

def compare(pred, gt_csv):
    gt = list(csv.DictReader(open(gt_csv, encoding='utf-8-sig')))
    keys = [k for k in gt[0].keys() if k not in ('column_index', 'error')]
    stats = {k: [0, 0] for k in keys}
    for g in gt:
        ci = int(g['column_index'])
        if ci >= len(pred): continue
        for k in keys:
            stats[k][1] += 1
            if normalize(pred[ci].get(k, ''), True) == normalize(g[k], True):
                stats[k][0] += 1
    return stats, gt

if __name__ == '__main__':
    img, side, gtcsv = sys.argv[1], sys.argv[2], sys.argv[3]
    pred = read_page(img, side)
    stats, gt = compare(pred, gtcsv)
    tot = [0, 0]
    for k, (a, n) in stats.items():
        print(f'{k:18s} {a:3d}/{n:3d}  {a/n*100:5.1f}%'); tot[0] += a; tot[1] += n
    print(f'{"ALL":18s} {tot[0]}/{tot[1]}  {tot[0]/tot[1]*100:.1f}%')
    print('--- 例（予測 | 正解）')
    for g in gt[:4]:
        ci = int(g['column_index'])
        for k in ('uma_mei', 'sanchi', 'chichi_uma', 'haha_no_fubo', 'taikou', 'tokuchou'):
            print(f'  col{ci} {k}: {pred[ci].get(k,"")} | {g[k]}')
