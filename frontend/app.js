// frontend/app.js
let stockChartInstance = null;

document.getElementById('predictBtn').addEventListener('click', async () => {
    const ticker = document.getElementById('tickerInput').value.trim();
    const epochs = parseInt(document.getElementById('epochInput').value);
    
    const statusBox = document.getElementById('statusBox');
    const predictBtn = document.getElementById('predictBtn');
    
    if(!ticker) return alert("Please enter a stock ticker symbol!");

    // UI Loading State
    statusBox.className = "p-4 rounded-lg text-center font-semibold bg-blue-900/50 text-blue-300 border border-blue-700";
    statusBox.innerText = `🤖 Downloading data and training model for ${ticker.toUpperCase()}... Please wait around 10-30 seconds.`;
    statusBox.classList.remove('hidden');
    predictBtn.disabled = true;
    predictBtn.classList.add('opacity-50');

    try {
        const response = await fetch('http://127.0.0.1:8000/api/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ ticker: ticker, epochs: epochs })
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail || "Failed to analyze ticker asset.");
        }

        // Render Cards Metrics
        document.getElementById('lastPriceVal').innerText = `$${data.last_actual_price}`;
        document.getElementById('predPriceVal').innerText = `$${data.predicted_price}`;
        
        const deltaVal = document.getElementById('deltaVal');
        if (data.price_change >= 0) {
            deltaVal.className = "text-sm font-semibold text-green-400";
            deltaVal.innerText = `▲ +$${data.price_change} (Bullish)`;
        } else {
            deltaVal.className = "text-sm font-semibold text-red-400";
            deltaVal.innerText = `▼ $${data.price_change} (Bearish)`;
        }

        // Render Graph
        renderChart(data);
        
        statusBox.className = "p-4 rounded-lg text-center font-semibold bg-green-900/50 text-green-300 border border-green-700";
        statusBox.innerText = "✨ Model analyzed successfully!";
        
    } catch (error) {
        statusBox.className = "p-4 rounded-lg text-center font-semibold bg-red-900/50 text-red-300 border border-red-700";
        statusBox.innerText = `❌ Error: ${error.message}`;
    } finally {
        predictBtn.disabled = false;
        predictBtn.classList.remove('opacity-50');
    }
});

function renderChart(data) {
    const ctx = document.getElementById('stockChart').getContext('2d');
    
    if (stockChartInstance) {
        stockChartInstance.destroy();
    }

    stockChartInstance = new Chart(ctx, {
        type: 'line',
        data: {
            labels: data.historical.dates,
            datasets: [
                {
                    label: 'Actual Price History',
                    data: data.historical.prices,
                    borderColor: '#00F5D4',
                    borderWidth: 2,
                    pointRadius: 0,
                    fill: false
                },
                {
                    label: 'LSTM Validation/Backtest',
                    data: [
                        ...Array(data.historical.dates.length - data.backtest.predictions.length).fill(null),
                        ...data.backtest.predictions
                    ],
                    borderColor: '#FF007F',
                    borderWidth: 2,
                    borderDash: [5, 5],
                    pointRadius: 0,
                    fill: false
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: { grid: { color: '#374151' }, ticks: { color: '#9CA3AF' } },
                y: { grid: { color: '#374151' }, ticks: { color: '#9CA3AF' } }
            },
            plugins: {
                legend: { labels: { color: '#F3F4F6' } }
            }
        }
    });
}