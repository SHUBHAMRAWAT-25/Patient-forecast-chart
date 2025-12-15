import React from "react";
import Plot from "react-plotly.js";

function ForecastChart({ data }) {
  const time = data.map(d => new Date(d.datetime));
  const actual = data.map(d => d.actual_patients ?? null);
  const predicted = data.map(d => Math.max(0, d.yhat));
  const upper = data.map(d => Math.max(0, d.yhat_upper));
  const lower = data.map(d => Math.max(0, d.yhat_lower));

  return (
    <Plot
      data={[
        {
          x: [...time, ...time.slice().reverse()],
          y: [...upper, ...lower.slice().reverse()],
          fill: "toself",
          fillcolor: "rgba(255, 215, 0, 0.35)",
          line: { color: "transparent" },
          name: "Expected Load Range",
          hoverinfo: "skip"
        },
        {
          x: time,
          y: predicted,
          mode: "lines+markers",
          name: "AI Predicted Flow",
          line: { color: "#1f77b4", width: 3 }
        },
        {
          x: time,
          y: actual,
          mode: "lines+markers",
          name: "Actual Patient Flow",
          line: { color: "#000", width: 3 }
        }
      ]}
      layout={{
        title: {
          text: "Patient Forecast (Next 12 Hours)",
          font: { color: "black", size: 20 }
        },

        // 🔥 FIXED AXIS LABEL VISIBILITY
        xaxis: {
          title: {
            text: "DateTime",
            font: { color: "black", size: 16 }
          },
          tickformat: "%I:%M %p",
          color: "black"
        },

        yaxis: {
          title: {
            text: "Patient Counts",
            font: { color: "black", size: 16 }
          },
          rangemode: "tozero",
          color: "black"
        },

        plot_bgcolor: "#ffffff",
        paper_bgcolor: "#ffffff",
        hovermode: "x unified",
        legend: { orientation: "h", y: -0.25 }
      }}
      config={{ responsive: true }}
      style={{ width: "100%", height: "500px" }}
    />
  );
}

export default ForecastChart;
