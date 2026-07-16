set -e
cd /c/Users/rabas/git/keiba-ocr
run() {
  echo "=== $3 ==="
  PYTHONIOENCODING=utf-8 python -m src.pipeline --image samples/1031742_$1.jpg \
    --out output/$3.csv --page $2 --header-band "0.14,0.22" 2>&1 | grep -E "列を検出|done"
}
run 0111 right page02_right ; run 0111 left page03_left
run 0112 right page04_right ; run 0112 left page05_left
run 0113 right page06_right ; run 0113 left page07_left
run 0114 right page08_right
echo "REVIEWED PAGES DONE"
