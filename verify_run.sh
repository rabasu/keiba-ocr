set -e
cd /c/Users/rabas/git/keiba-ocr
run() { # koma side pageid extra
  echo "=== $3 ==="
  PYTHONIOENCODING=utf-8 python -m src.pipeline --image samples/1031742_$1.jpg \
    --out output/verify_$3.csv --page $2 --header-band "0.14,0.22" $4 2>&1 | tail -2
}
run 0111 right page02_right "--skip-columns 0"
run 0111 left  page03_left  ""
run 0112 right page04_right ""
run 0112 left  page05_left  ""
run 0113 right page06_right ""
run 0113 left  page07_left  ""
run 0114 right page08_right ""
run 0114 left  page09_left  ""
run 0115 right page10_right ""
echo "ALL DONE"
