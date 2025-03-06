import React, { useEffect, useState } from "react";
import {
  Layout,
  List,
  Card,
  Input,
  Button,
  Spin,
  Typography,
  Row,
  Col,
  Popconfirm,
  message,
  Form,
  Modal,
} from "antd";
import { DeleteOutlined, PlusOutlined } from "@ant-design/icons";
import chatApi from "../../../services/chatService";
import { useAuth } from "../../../contexts/AuthContext/AuthContext";
import MarkdownViewer from "../../../shared/components/markdown/MarkdownViewer";

const { Text } = Typography;
const { Sider, Content } = Layout;

const ChatDashboard = () => {
  const { user } = useAuth();
  const [chats, setChats] = useState([]);
  const [selectedChat, setSelectedChat] = useState(null);
  const [messageInput, setMessageInput] = useState("");
  const [chatHistory, setChatHistory] = useState([]);
  const [loading, setLoading] = useState(false);
  const [isModalVisible, setIsModalVisible] = useState(false);
  const [newChatName, setNewChatName] = useState("");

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

  const fetchChatHistory = async (chatId) => {
    try {
      const token = localStorage.getItem("token");
      const response = await chatApi.fetchChatHistory(token, chatId);
      console.log('chat history', response)
      setChatHistory(response.data || []);
    } catch (error) {
      console.error(
        "Failed to fetch chat history:",
        error.response?.data || error.message
      );
    }
  };

  const handleChatClick = (chat) => {
    setSelectedChat(chat);
    fetchChatHistory(chat.chat_id);
  };

  const handleMessageSubmit = async (e) => {
    e.preventDefault();
    if (!messageInput.trim()) {
      message.warning("Message cannot be empty.");
      return;
    }
    setLoading(true);
    try {
      const token = localStorage.getItem("token");
      const response = await chatApi.addMessage(token, selectedChat.chat_id, {
        role: "user",
        content: messageInput,
      });
      setChatHistory((prevHistory) => [
        ...prevHistory,
        {
          role: "user",
          content: messageInput,
          timestamp: new Date().toISOString(),
        },
        {
          role: "assistant",
          content: response.data.response,
          timestamp: new Date().toISOString(),
        },
      ]);
      setMessageInput("");
    } catch (error) {
      console.error(
        "Failed to send message:",
        error.response?.data || error.message
      );
      message.error("Failed to send message.");
    } finally {
      setLoading(false);
    }
  };

  const showModal = () => {
    setIsModalVisible(true);
  };

  const handleCancel = () => {
    setIsModalVisible(false);
    setNewChatName("");
  };

  const handleCreateNewChat = async () => {
    if (!newChatName.trim()) {
      message.warning("Chat name cannot be empty.");
      return;
    }
    try {
      const token = localStorage.getItem("token");
      const response = await chatApi.createChat(token, { title: newChatName });
      const newChat = response.data;
      setChats((prevChats) => [
        ...prevChats,
        {
          chat_id: newChat.chat_id,
          title: newChatName,
          created_at: new Date().toISOString(),
        },
      ]);
      setSelectedChat(newChat);
      setIsModalVisible(false);
      setNewChatName("");
      message.success("New chat created successfully!");
    } catch (error) {
      console.error(
        "Failed to create new chat:",
        error.response?.data || error.message
      );
      message.error("Failed to create new chat.");
    }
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
        setChatHistory([]);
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
    <Layout style={{ minHeight: "100vh" }}>
      {/* Sidebar */}
      <Sider
        width={300}
        theme="light"
        style={{ background: "#f5f5f5", padding: "20px" }}
      >
        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            marginBottom: "20px",
          }}
        >
          <h3 style={{ fontWeight: "bold" }}>Your Chats</h3>
          <Button type="primary" icon={<PlusOutlined />} onClick={showModal}>
            New Chat
          </Button>
        </div>
        <List
          dataSource={chats}
          renderItem={(chat) => (
            <List.Item
              key={chat.chat_id}
              onMouseEnter={(e) => {
                const trashIcon = e.currentTarget.querySelector(".trash-icon");
                if (trashIcon) trashIcon.style.visibility = "visible";
              }}
              onMouseLeave={(e) => {
                const trashIcon = e.currentTarget.querySelector(".trash-icon");
                if (trashIcon) trashIcon.style.visibility = "hidden";
              }}
              onClick={() => handleChatClick(chat)}
              style={{
                cursor: "pointer",
                padding: "10px",
                borderRadius: "8px",
                backgroundColor:
                  selectedChat?.chat_id === chat.chat_id
                    ? "#d1e7fd"
                    : "transparent",
                transition: "background-color 0.3s",
                position: "relative",
              }}
            >
              <Text strong>{chat.title}</Text>
              <Popconfirm
                title="Are you sure you want to delete this chat?"
                onConfirm={() => handleDeleteChat(chat.chat_id)}
                okText="Yes"
                cancelText="No"
              >
                <Button
                  className="trash-icon"
                  type="text"
                  icon={<DeleteOutlined style={{ color: "#ff4d4f" }} />}
                  style={{
                    position: "absolute",
                    right: "10px",
                    top: "50%",
                    transform: "translateY(-50%)",
                    visibility: "hidden",
                  }}
                />
              </Popconfirm>
            </List.Item>
          )}
        />
      </Sider>

      {/* Main Content */}
      <Content
        style={{ padding: "20px", background: "#fff", minHeight: "100vh" }}
      >
        {selectedChat ? (
          <div>
            {/* Chat Header */}
            <h2 style={{ marginBottom: "20px" }}>Chat: {selectedChat.title}</h2>

            {/* Chat History */}
            <Card
              style={{
                height: "600px",
                overflowY: "auto",
                marginBottom: "20px",
              }}
            >
              {chatHistory.map((msg, index) => (
                <div key={index} style={{ marginBottom: "10px" }}>
                  <Text strong>
                    {msg.role === "user" ? "You:" : "Assistant:"}
                  </Text>{" "}
                  <MarkdownViewer markdownContent={msg.content} />
                </div>
              ))}
            </Card>

            {/* Message Input */}
            <form onSubmit={handleMessageSubmit}>
              <Row gutter={16}>
                <Col span={20}>
                  <Input
                    value={messageInput}
                    onChange={(e) => setMessageInput(e.target.value)}
                    placeholder="Type your message here..."
                    style={{ width: "100%" }}
                  />
                </Col>
                <Col span={4}>
                  <Button
                    type="primary"
                    htmlType="submit"
                    block
                    loading={loading}
                  >
                    Send
                  </Button>
                </Col>
              </Row>
            </form>
          </div>
        ) : (
          <div style={{ textAlign: "center", marginTop: "50px" }}>
            <Text strong>Select or create a chat to start messaging</Text>
          </div>
        )}
      </Content>

      {/* Modal for Creating New Chat */}
      <Modal
        title="Create New Chat"
        visible={isModalVisible}
        onCancel={handleCancel}
        footer={[
          <Button key="cancel" onClick={handleCancel}>
            Cancel
          </Button>,
          <Button key="create" type="primary" onClick={handleCreateNewChat}>
            Create
          </Button>,
        ]}
      >
        <Form layout="vertical">
          <Form.Item label="Chat Name" required>
            <Input
              value={newChatName}
              onChange={(e) => setNewChatName(e.target.value)}
              placeholder="Enter chat name"
            />
          </Form.Item>
        </Form>
      </Modal>
    </Layout>
  );
};

export default ChatDashboard;
