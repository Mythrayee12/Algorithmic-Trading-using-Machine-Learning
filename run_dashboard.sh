#!/bin/bash
# Launch Script for Stock Price Prediction Dashboard
DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
cd "$DIR"

echo "================================================================"
echo " Starting Stock Price Prediction Dashboard (Streamlit)..."
echo " Directory: $DIR"
echo " URL: http://localhost:8501"
echo "================================================================"

if [ -f "venv/bin/python3" ]; then
    ./venv/bin/python3 -m streamlit run app.py --server.port=8501
else
    python3 -m streamlit run app.py --server.port=8501
fi
