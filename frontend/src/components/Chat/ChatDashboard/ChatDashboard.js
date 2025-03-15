import React, { useEffect, useState } from "react";
import { Layout, Button, message } from "antd";
import { useAuth } from "../../../contexts/AuthContext/AuthContext";
import ChatSidebar from "../ChatSidbar/ChatSidebar";
import ChatContent from "../ChatContent/ChatContent";
import chatApi from "../../../services/chatService";
import "./ChatDashboard.css";
const { Sider, Content } = Layout;

const ChatDashboard = () => {
  const { user } = useAuth();
  const [chats, setChats] = useState([]);
  const [selectedChat, setSelectedChat] = useState(null);

  // Fetch all chats for the user
  useEffect(() => {
    fetchChats();
  }, []);

  const fetchChats = async () => {
    try {
      const token = localStorage.getItem("token");
      const response = await chatApi.fetchChats(token);
      setChats(response.data);
    } catch (error) {
      console.error(
        "Failed to fetch chats:",
        error.response?.data || error.message
      );
    }
  };

  const handleChatClick = (chat) => {
    setSelectedChat(chat);
  };

  const handleDeleteChat = async (chatId) => {
    try {
      const token = localStorage.getItem("token");
      await chatApi.deleteChat(token, chatId);
      setChats((prevChats) =>
        prevChats.filter((chat) => chat.chat_id !== chatId)
      );
      if (selectedChat && selectedChat.chat_id === chatId) {
        setSelectedChat(null);
      }
      message.success("Chat deleted successfully!");
    } catch (error) {
      console.error(
        "Failed to delete chat:",
        error.response?.data || error.message
      );
      message.error("Failed to delete chat.");
    }
  };

  return (
    <Layout style={{ backgroundColor: "#f5f5f5", overflow: "hidden" }}>
      {/* Sidebar */}
      <Sider
        width={300}
        style={{
          background: "#fff",
          borderRight: "1px solid #ddd",
          height: "calc(100vh - 64px)",
        }}
      >
        <ChatSidebar
          chats={chats}
          selectedChat={selectedChat}
          onChatClick={handleChatClick}
          onDeleteChat={handleDeleteChat}
          fetchChats={fetchChats}
        />
      </Sider>

      {/* Main Content */}
      <Content style={{ padding: "20px", overflowY: "auto" }}>
        {selectedChat ? (
          <ChatContent chat={selectedChat} fetchChats={fetchChats} />
        ) : (
          <div
            style={{
              display: "flex",
              flexDirection: "column",
              alignItems: "center",
              justifyContent: "center",
              height: "100%",
              color: "#666",
              padding: "20px",
            }}
          >
            <div
              style={{
                background: "#f5f5f5",
                borderRadius: "12px",
                padding: "30px",
                marginBottom: "20px",
                boxShadow: "0 4px 8px rgba(0, 0, 0, 0.05)",
              }}
            >
              <img
                src="https://cdn-icons-png.flaticon.com/512/1041/1041916.png"
                alt="Empty chat illustration"
                style={{
                  width: "120px",
                  height: "120px",
                  opacity: "0.7",
                }}
              />
            </div>
            <h2
              style={{
                fontSize: "24px",
                fontWeight: "500",
                marginBottom: "12px",
                color: "#333",
              }}
            >
              Let's explore knowledge with AI
            </h2>
            <p
              style={{
                fontSize: "16px",
                color: "#666",
                textAlign: "center",
                maxWidth: "500px",
              }}
            >
              Select or create a chat to start messaging
            </p>
            <Button
              type="primary"
              className="primary-btn"
              size="large"
              onClick={() => {
                const sidebarButton = document.querySelector(".primary-btn");
                if (sidebarButton) {
                  sidebarButton.click();
                }
              }}
            >
              Start New Chat
            </Button>
          </div>
        )}
      </Content>
    </Layout>
  );
};

export default ChatDashboard;
