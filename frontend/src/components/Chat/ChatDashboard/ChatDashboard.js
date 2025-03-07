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
  Upload,
} from "antd";
import {
  DeleteOutlined,
  PlusOutlined,
  UploadOutlined,
} from "@ant-design/icons";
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
  const [documents, setDocuments] = useState([]); // State to hold documents for the selected chat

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
    // e.preventDefault();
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
        setDocuments([]); // Clear documents when the chat is deleted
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
      fetchDocumentsForChat(selectedChat.chat_id); // Refresh the document list
    } catch (error) {
      setDocLoading(false);
      console.error(
        "Failed to upload document:",
        error.response?.data || error.message
      );
      message.error("Failed to upload document.");
    }
  };

  return (
    <Layout style={{ minHeight: "100vh" }}>
      {/* Sidebar */}
      <Sider width={300} style={{ background: "#fff" }}>
        <div style={{ padding: "20px" }}>
          <h3>Your Chats</h3>
          <List
            dataSource={chats}
            renderItem={(chat) => (
              <List.Item
                onMouseEnter={(e) => {
                  const trashIcon =
                    e.currentTarget.querySelector(".trash-icon");
                  if (trashIcon) trashIcon.style.visibility = "visible";
                }}
                onMouseLeave={(e) => {
                  const trashIcon =
                    e.currentTarget.querySelector(".trash-icon");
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
                  title="Are you sure you want to delete this chat?"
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
                      zIndex: 999,
                    }}
                  />
                </Popconfirm>
              </List.Item>
            )}
          />
          <Button
            type="primary"
            onClick={showModal}
            style={{ marginTop: "20px" }}
          >
            New Chat
          </Button>
        </div>
      </Sider>

      {/* Main Content */}
      <Content style={{ padding: "20px" }}>
        {selectedChat ? (
          <>
            {/* Chat Header */}
            <h3>Chat: {selectedChat.title}</h3>

            {/* Uploaded Documents Section */}
            <Card title="Uploaded Documents" style={{ marginBottom: "20px" }}>
              {documents.length > 0 ? (
                <List
                  dataSource={documents}
                  renderItem={(doc) => (
                    <List.Item
                      key={doc.kb_id}
                      actions={[
                        <Popconfirm
                          title="Are you sure you want to remove this document?"
                          onConfirm={async () => {
                            try {
                              const token = localStorage.getItem("token");
                              await documentApi.removeKnowledgeBaseFromChat(
                                token,
                                doc.kb_id,
                                selectedChat.chat_id
                              );
                              message.success("Document removed successfully.");
                              fetchDocumentsForChat(selectedChat.chat_id); // Refresh the document list
                            } catch (error) {
                              message.error("Failed to remove document.");
                            }
                          }}
                          okText="Yes"
                          cancelText="No"
                        >
                          <Button type="link" danger>
                            Remove
                          </Button>
                        </Popconfirm>,
                      ]}
                    >
                      <Text>
                        {doc.name} ({doc.file_name})
                      </Text>
                    </List.Item>
                  )}
                />
              ) : (
                <Text>No documents uploaded for this chat.</Text>
              )}
            </Card>

            {/* Document Upload */}
            {!docLoading?<Upload
              beforeUpload={(file) => {
                handleFileUpload(file);
                return false; // Prevent default upload behavior
              }}
              showUploadList={false}
            >
              <Button
                icon={<UploadOutlined />}
                style={{ marginBottom: "20px" }}
              >
                Upload Document
              </Button>
            </Upload>: <div>Document Uploading ... </div>}

            {/* Chat History */}
            <Card
              title="Chat History"
              style={{ height: "calc(100vh - 500px)", overflowY: "auto" }}
            >
              {chatHistory.map((msg, index) => (
                <div key={index}>
                  <strong>{msg.role === "user" ? "You:" : "Assistant:"}</strong>{" "}
                  <MarkdownViewer content={msg.content} />
                </div>
              ))}
            </Card>

            {/* Message Input */}
            <Form
              onFinish={handleMessageSubmit}
              layout="inline"
              style={{ marginTop: "20px" }}
            >
              <Form.Item style={{ flex: 1 }}>
                <Input
                  value={messageInput}
                  onChange={(e) => setMessageInput(e.target.value)}
                  placeholder="Type your message here..."
                  style={{ width: "100%" }}
                />
              </Form.Item>
              <Button type="primary" htmlType="submit" loading={loading}>
                Send
              </Button>
            </Form>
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
