import React, { useEffect, useState } from "react";
import {
  BrowserRouter as Router,
  Routes,
  Route,
  Navigate,
  useNavigate,
} from "react-router-dom";
import { Layout, Menu, Button, Row, Col } from "antd";
import {
  LoginOutlined,
  UserAddOutlined,
  LogoutOutlined,
  MenuOutlined,
  UserOutlined,
} from "@ant-design/icons";
import { useAuth } from "./contexts/AuthContext/AuthContext";
import Login from "./components/Auth/Login/Login";
import Signup from "./components/Auth/Signup/Signup";
import ChatDashboard from "./components/Chat/ChatDashboard/ChatDashboard";
import ProtectedRoute from "./routes/ProtectedRoutes";

const { Header, Content, Footer } = Layout;

function App() {
  const [user, setUser] = useState();
  const [loading, setLoading] = useState(true);
  const { logout } = useAuth();
  const navigate = useNavigate();
  const token = localStorage.getItem("token");

  const handleLogout = () => {
    logout();
    setUser(null);
    navigate("/login", { replace: true });
  };

  useEffect(() => {
    if (token) {
      console.log("token from app", token);
      setUser({ token });
    } else {
      setUser(null);
    }
    setLoading(false);
  }, [token]);

  if (loading) {
    return <div>Loading...</div>;
  }

  return (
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
        <Menu
          theme="dark"
          mode="horizontal"
          selectedKeys={[]}
          overflowedIndicator={user ? <UserOutlined /> : <MenuOutlined />}
        >
          {user ? (
            <>
              <Menu.Item
                key="logout"
                onClick={handleLogout}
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
  );
}

export default App;
