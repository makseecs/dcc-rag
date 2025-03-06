import React from "react";
import ReactDOM from "react-dom/client";
import { ConfigProvider } from "antd";
import App from "./App";
import { AuthProvider } from "./contexts/AuthContext/AuthContext";

const root = ReactDOM.createRoot(document.getElementById("root"));
root.render(
    <ConfigProvider
        theme={{
            token: {
                colorPrimary: "#1890ff", // Change primary color
                borderRadius: 8, // Increase border radius
                fontSize: 16, // Increase default font size
            },
        }}
    >
        <AuthProvider>
            <App />
        </AuthProvider>
    </ConfigProvider>
);