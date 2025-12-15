import React, { useEffect, useState } from "react";
import ForecastChart from "./ForecastChart";

function App() {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    // ✅ Updated endpoint to fetch hourly forecast JSON
    fetch("http://127.0.0.1:8001/forecast/hourly") // or replace with '/outputs/hourly_forecast.json' if served directly
      .then((res) => {
        if (!res.ok) throw new Error("API failed");
        return res.json();
      })
      .then((json) => {
        console.log("✅ Hourly forecast data:", json);
        setData(json);
      })
      .catch((err) => {
        console.error("❌ API error:", err);
        setError(err.message);
      });
  }, []);

  if (error) return <h3>Error: {error}</h3>;
  if (!data) return <h3>Loading hourly forecast…</h3>;

  return (
    <div style={{ padding: 20 }}>
      <h2>📈 Patient Forecast (Hourly)</h2>
      <ForecastChart data={data} />
    </div>
  );
}

export default App;
