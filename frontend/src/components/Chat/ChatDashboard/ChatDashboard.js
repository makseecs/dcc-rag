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
      console.error("Failed to fetch chats:", error.response?.data || error.message);
    }
  };

  const handleChatClick = (chat) => {
    setSelectedChat(chat);
  };

  const handleDeleteChat = async (chatId) => {
    try {
      const token = localStorage.getItem("token");
      await chatApi.deleteChat(token, chatId);
      setChats((prevChats) => prevChats.filter((chat) => chat.chat_id !== chatId));
      if (selectedChat && selectedChat.chat_id === chatId) {
        setSelectedChat(null);
      }
      message.success("Chat deleted successfully!");
    } catch (error) {
      console.error("Failed to delete chat:", error.response?.data || error.message);
      message.error("Failed to delete chat.");
    }
  };

  return (
    <Layout style={{ backgroundColor: "#f5f5f5", overflow: "hidden" }}>
      {/* Sidebar */}
      <Sider width={300} style={{ background: "#fff", borderRight: "1px solid #ddd" }}>
        <ChatSidebar
          chats={chats}
          selectedChat={selectedChat}
          onChatClick={handleChatClick}
          onDeleteChat={handleDeleteChat}
        />
      </Sider>

      {/* Main Content */}
      <Content style={{ padding: "20px", overflowY: "auto" }}>
        {selectedChat ? (
          <ChatContent chat={selectedChat} />
        ) : (
          <div className="emptyTitle">Select or create a chat to start messaging</div>
        )}
      </Content>
    </Layout>
  );
};

export default ChatDashboard;