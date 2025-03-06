import React from "react";
import ReactDOM from "react-dom/client";
import { ConfigProvider } from "antd";
import App from "./App";
import { AuthProvider } from "./contexts/AuthContext/AuthContext";
import { BrowserRouter as Router } from "react-router-dom";

const root = ReactDOM.createRoot(document.getElementById("root"));
root.render(
  <ConfigProvider theme={{ /* your theme config */ }}>
    <Router>
      <AuthProvider>
        <App />
      </AuthProvider>
    </Router>
  </ConfigProvider>
);