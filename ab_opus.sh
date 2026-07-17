set -e
cd /c/Users/rabas/git/keiba-ocr
export KEIBA_OCR_MODEL=claude-opus-4-8
export PYTHONIOENCODING=utf-8
run() { # image side out
  echo "=== $3 ($KEIBA_OCR_MODEL) ==="
  python -m src.pipeline --image samples/$1.jpg --out output/$3.csv \
    --page $2 --header-band "0.14,0.22" 2>&1 | tail -3
}
run 1031742_0112 right ab_op_page04_right_r1
run 1031742_0112 left  ab_op_page05_left_r1
run 1031742_0112 right ab_op_page04_right_r2
run 1031742_0112 left  ab_op_page05_left_r2
echo "AB DONE"
