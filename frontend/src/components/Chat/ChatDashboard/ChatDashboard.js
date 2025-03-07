import React, { useEffect, useState } from "react";
import {
  Layout,
  List,
  Input,
  Button,
  Spin,
  Typography,
  Row,
  Col,
  Card,
  Popconfirm,
  message,
  Form,
  Modal,
  Upload,
} from "antd";
import { DeleteOutlined, PaperClipOutlined } from "@ant-design/icons";
import chatApi from "../../../services/chatService";
import { useAuth } from "../../../contexts/AuthContext/AuthContext";
import MarkdownViewer from "../../../shared/components/markdown/MarkdownViewer";
import documentApi from "../../../services/documentService";
import axios from "axios";

const { Text } = Typography;
const { Sider, Content } = Layout;

const ChatDashboard = () => {
  const { user } = useAuth();
  const [chats, setChats] = useState([]);
  const [selectedChat, setSelectedChat] = useState(null);
  const [messageInput, setMessageInput] = useState("");
  const [chatHistory, setChatHistory] = useState([]);
  const [loading, setLoading] = useState(false);
  const [docLoading, setDocLoading] = useState(false);
  const [isModalVisible, setIsModalVisible] = useState(false);
  const [newChatName, setNewChatName] = useState("");
  const [documents, setDocuments] = useState([]);

  // Fetch all chats for the user
  useEffect(() => {
    fetchChats();
  }, []);

  // Fetch documents for the selected chat
  useEffect(() => {
    if (selectedChat) {
      fetchDocumentsForChat(selectedChat.chat_id);
    }
  }, [selectedChat]);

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
      setChatHistory(response.data || []);
    } catch (error) {
      console.error(
        "Failed to fetch chat history:",
        error.response?.data || error.message
      );
    }
  };

  const fetchDocumentsForChat = async (chatId) => {
    try {
      const token = localStorage.getItem("token");
      const response = await documentApi.fetchDocumentsForChat(token, chatId);
      setDocuments(response.data);
    } catch (error) {
      console.error(
        "Failed to fetch documents for chat:",
        error.response?.data || error.message
      );
      message.error("Failed to fetch documents.");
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
        setDocuments([]);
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

  const handleFileUpload = async (file) => {
    const formData = new FormData();
    formData.append("file", file);

    try {
      setDocLoading(true);
      const token = localStorage.getItem("token");
      const response = await documentApi.uploadDocument(
        token,
        formData,
        selectedChat.chat_id
      );
      if (response.status === 200) {
        setDocLoading(false);
        message.success("Document uploaded successfully!");
      }
      fetchDocumentsForChat(selectedChat.chat_id);
    } catch (error) {
      setDocLoading(false);
      console.error(
        "Failed to upload document:",
        error.response?.data || error.message
      );
      message.error("Failed to upload document.");
    }
  };

  const handleDragOver = (e) => {
    e.preventDefault();
  };

  const handleDrop = (e) => {
    e.preventDefault();
    const files = e.dataTransfer.files;
    if (files.length > 0) {
      handleFileUpload(files[0]);
    }
  };

  return (
    <Layout style={{ height: "100vh", backgroundColor: "#f5f5f5" }}>
      {/* Sidebar */}
      <Sider
        width={300}
        style={{ background: "#fff", borderRight: "1px solid #ddd" }}
      >
        <div
          style={{
            padding: "20px",
            fontWeight: "bold",
            borderBottom: "1px solid #ddd",
          }}
        >
          Your Chats
        </div>
        <List
          dataSource={chats}
          renderItem={(chat) => (
            <List.Item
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
              {chat.title}
              <Popconfirm
                title="Are you sure to delete this chat?"
                onConfirm={() => handleDeleteChat(chat.chat_id)}
                okText="Yes"
                cancelText="No"
              >
                <DeleteOutlined
                  className="trash-icon"
                  style={{
                    position: "absolute",
                    right: "10px",
                    top: "50%",
                    transform: "translateY(-50%)",
                    visibility: "hidden",
                    color: "#ff4d4f",
                  }}
                />
              </Popconfirm>
            </List.Item>
          )}
        />
        <Button type="primary" onClick={showModal} style={{ margin: "20px" }}>
          New Chat
        </Button>
      </Sider>

      {/* Main Content */}
      <Content style={{ padding: "20px", overflowY: "auto" }}>
        {selectedChat ? (
          <>
            <div
              style={{
                fontWeight: "bold",
                marginBottom: "20px",
                fontSize: "1.5rem",
              }}
            >
              Chat: {selectedChat.title}
            </div>

            {/* Uploaded Documents Section */}
            <div style={{ marginBottom: "20px" }}>
              {documents.length > 0 ? (
                <List
                  header={<div>Uploaded Documents</div>}
                  dataSource={documents}
                  renderItem={(doc) => (
                    <List.Item>
                      {doc.name} ({doc.file_name})
                      <Popconfirm
                        title="Are you sure to remove this document?"
                        onConfirm={async () => {
                          try {
                            const token = localStorage.getItem("token");
                            await documentApi.removeKnowledgeBaseFromChat(
                              token,
                              doc.kb_id,
                              selectedChat.chat_id
                            );
                            message.success("Document removed successfully.");
                            fetchDocumentsForChat(selectedChat.chat_id);
                          } catch (error) {
                            message.error("Failed to remove document.");
                          }
                        }}
                        okText="Yes"
                        cancelText="No"
                      >
                        <Button type="link">Remove</Button>
                      </Popconfirm>
                    </List.Item>
                  )}
                />
              ) : (
                <Text>No documents uploaded for this chat.</Text>
              )}
            </div>

            {/* Chat History */}
            <Card
              style={{
                maxHeight: "400px",
                overflowY: "auto",
                marginBottom: "20px",
              }}
            >
              {chatHistory.map((msg, index) => (
                <div
                  key={index}
                  style={{
                    marginBottom: "15px",
                    display: "flex",
                    flexDirection: msg.role === "user" ? "row-reverse" : "row",
                  }}
                >
                  {/* Message Bubble */}
                  <div
                    style={{
                      backgroundColor:
                        msg.role === "user" ? "#d1e7fd" : "#f5f5f5", // Light blue for user, light grey for assistant
                      padding: "10px 15px",
                      borderRadius: "16px",
                      maxWidth: "80%",
                      boxShadow: "0 2px 4px rgba(0, 0, 0, 0.1)",
                      wordBreak: "break-word",
                    }}
                  >
                    <strong>
                      {msg.role === "user" ? "You:" : "Assistant:"}
                    </strong>{" "}
                    <MarkdownViewer content={msg.content} />
                  </div>
                </div>
              ))}
            </Card>

            {/* Message Input */}
            <form
              onSubmit={handleMessageSubmit}
              style={{ display: "flex", gap: "10px" }}
            >
              <Input
                value={messageInput}
                onChange={(e) => setMessageInput(e.target.value)}
                placeholder="Type your message here..."
                style={{
                  flex: 1,
                  padding: "10px",
                  borderRadius: "4px",
                  border: "1px solid #ddd",
                }}
              />
              <Upload
                beforeUpload={(file) => {
                  handleFileUpload(file);
                  return false; // Prevent default upload behavior
                }}
                showUploadList={false}
              >
                <Button icon={<PaperClipOutlined />} loading={docLoading}>
                  Attach
                </Button>
              </Upload>
              <Button type="primary" htmlType="submit" loading={loading}>
                Send
              </Button>
            </form>

            {/* Drag and Drop Area */}
            <div
              onDragOver={handleDragOver}
              onDrop={handleDrop}
              style={{
                marginTop: "20px",
                padding: "20px",
                border: "2px dashed #ccc",
                textAlign: "center",
                color: "#aaa",
                borderRadius: "8px",
              }}
            >
              Drag and drop a document here to upload
            </div>
          </>
        ) : (
          <Text>Select or create a chat to start messaging</Text>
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
        <Input
          value={newChatName}
          onChange={(e) => setNewChatName(e.target.value)}
          placeholder="Enter chat name"
        />
      </Modal>
    </Layout>
  );
};

export default ChatDashboard;
