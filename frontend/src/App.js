import React, { useEffect, useState } from "react";
import {
  BrowserRouter as Router,
  Routes,
  Route,
  Navigate,
} from "react-router-dom";
import { Layout, Menu, Button, Row, Col } from "antd";
import {
  LoginOutlined,
  UserAddOutlined,
  LogoutOutlined,
} from "@ant-design/icons";
import { useAuth } from "./contexts/AuthContext/AuthContext";
import Login from "./components/Auth/Login/Login";
import Signup from "./components/Auth/Signup/Signup";
import ChatDashboard from "./components/Chat/ChatDashboard/ChatDashboard";
import ProtectedRoute from "./routes/ProtectedRoutes";

const { Header, Content, Footer } = Layout;

function App() {
  const [user, setUser] = useState();
  const { logout } = useAuth();
  const token = localStorage.getItem("token");
  useEffect(() => {
    if (token) {
      console.log("token from app", token);
      setUser({ token });
    }
  }, [token]);

  console.log("user from app", user);
  return (
    <Router>
      <Layout style={{ minHeight: "100vh" }}>
        {/* Header */}
        <Header style={{ display: "flex", alignItems: "center" }}>
          <div
            className="logo"
            style={{
              color: "white",
              fontSize: "20px",
              fontWeight: "bold",
              marginRight: "auto",
            }}
          >
            DCC RAG
          </div>
          <Menu theme="dark" mode="horizontal" selectedKeys={[]}>
            {user ? (
              <>
                <Menu.Item
                  key="logout"
                  onClick={logout}
                  icon={<LogoutOutlined />}
                >
                  Logout
                </Menu.Item>
              </>
            ) : (
              <>
                <Menu.Item key="login" icon={<LoginOutlined />}>
                  <a href="/login">Login</a>
                </Menu.Item>
                <Menu.Item key="signup" icon={<UserAddOutlined />}>
                  <a href="/signup">Signup</a>
                </Menu.Item>
              </>
            )}
          </Menu>
        </Header>

        {/* Main Content */}
        <Content style={{ padding: "20px" }}>
          <Row gutter={[16, 16]} justify="center">
            <Col xs={24} sm={24} md={20} lg={18} xl={16}>
              <Routes>
                {/* Public Routes */}
                <Route path="/login" element={<Login />} />
                <Route path="/signup" element={<Signup />} />

                {/* Protected Routes */}
                <Route
                  path="/dashboard"
                  element={
                    <ProtectedRoute user={user}>
                      <ChatDashboard />
                    </ProtectedRoute>
                  }
                />

                {/* Default Redirect */}
                <Route
                  path="/"
                  element={
                    user ? (
                      <Navigate to="/dashboard" replace />
                    ) : (
                      <Navigate to="/login" replace />
                    )
                  }
                />
              </Routes>
            </Col>
          </Row>
        </Content>

        {/* Footer */}
        <Footer style={{ textAlign: "center" }}>
          Chat Application ©2025 Created by DCC Technologies
        </Footer>
      </Layout>
    </Router>
  );
}

export default App;
