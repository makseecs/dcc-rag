import React, { useEffect, useRef, useState } from "react";
import {
  Card,
  Input,
  Button,
  Upload,
  List,
  Popconfirm,
  Typography,
  message,
} from "antd";
import { PaperClipOutlined } from "@ant-design/icons";
import MarkdownViewer from "../../../shared/components/markdown/MarkdownViewer";
import chatApi from "../../../services/chatService";
import documentApi from "../../../services/documentService";

import "./ChatContent.css";

const { Text } = Typography;

const ChatContent = ({ chat }) => {
  const [messageInput, setMessageInput] = useState("");
  const [chatHistory, setChatHistory] = useState([]);
  const [loading, setLoading] = useState(false);
  const [docLoading, setDocLoading] = useState(false);
  const [documents, setDocuments] = useState([]);
  const chatContainerRef = useRef(null);

  // Fetch chat history and documents
  useEffect(() => {
    fetchChatHistory(chat.chat_id);
    fetchDocumentsForChat(chat.chat_id);
  }, [chat]);

  // Scroll to the bottom when chatHistory updates
  useEffect(() => {
    if (chatContainerRef.current) {
      chatContainerRef.current.scrollTop =
        chatContainerRef.current.scrollHeight;
    }
  }, [chatHistory]);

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

  const handleMessageSubmit = async (e) => {
    e.preventDefault();
    if (!messageInput.trim()) {
      message.warning("Message cannot be empty.");
      return;
    }
    setLoading(true);
    try {
      const token = localStorage.getItem("token");
      const response = await chatApi.addMessage(token, chat.chat_id, {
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

  const handleFileUpload = async (file) => {
    const formData = new FormData();
    formData.append("file", file);

    try {
      setDocLoading(true);
      const token = localStorage.getItem("token");
      const response = await documentApi.uploadDocument(
        token,
        formData,
        chat.chat_id
      );
      if (response.status === 200) {
        setDocLoading(false);
        message.success("Document uploaded successfully!");
      }
      fetchDocumentsForChat(chat.chat_id);
    } catch (error) {
      setDocLoading(false);
      console.error(
        "Failed to upload document:",
        error.response?.data || error.message
      );
      message.error("Failed to upload document.");
    }
  };

  // Clear chat history
  const handleClearChatHistory = async () => {
    try {
      const token = localStorage.getItem("token");
      await chatApi.clearChatHistory(token, chat.chat_id); // Call backend API
      setChatHistory([]); // Clear local state
      message.success("Chat history cleared successfully!");
    } catch (error) {
      console.error(
        "Failed to clear chat history:",
        error.response?.data || error.message
      );
      message.error("Failed to clear chat history.");
    }
  };

  return (
    <>
      <div className="chatHeaderContainer">
        <div
          style={{
            fontWeight: "bold",
            marginBottom: "20px",
            fontSize: "1.5rem",
          }}
        >
          Chat: {chat.title}
        </div>
        {/* Clear Chat History Button */}
        <Button
          className="clearChatHistoryButton"
          type="default"
          onClick={handleClearChatHistory}
        >
          Clear Chat History
        </Button>
      </div>

      <div className="chatContentContainer">
  <div className="chatContainer">
    <Card ref={chatContainerRef} className="chatWindow">
      {/* Conditional Rendering for Empty Chat History */}
      {chatHistory.length === 0 ? (
        <div
          style={{
            textAlign: "center",
            padding: "20px",
            color: "#888",
            fontStyle: "italic",
          }}
        >
          No messages yet! Start chatting by typing a message below. 😊
        </div>
      ) : (
        chatHistory.map((msg, index) => (
          <div
            key={index}
            style={{
              marginBottom: "15px",
              display: "flex",
              flexDirection: msg.role === "user" ? "row-reverse" : "row",
            }}
          >
            <div
              style={{
                backgroundColor: msg.role === "user" ? "#d1e7fd" : "#f5f5f5",
                padding: "10px 15px",
                borderRadius: "16px",
                maxWidth: "80%",
                boxShadow: "0 2px 4px rgba(0, 0, 0, 0.1)",
                wordBreak: "break-word",
              }}
            >
              <strong>{msg.role === "user" ? "You:" : "Assistant:"}</strong>{" "}
              <MarkdownViewer content={msg.content} />
            </div>
          </div>
        ))
      )}
    </Card>

    {/* Message Input */}
    <form
      onSubmit={handleMessageSubmit}
      style={{ display: "flex", gap: "10px", alignItems: "center" }}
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
  </div>

  {/* Uploaded Documents Section */}
  {documents.length > 0 ? (
    <div className="documentContainer">
      <List
        header={<div className="documentTitle">Uploaded Documents</div>}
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
                    chat.chat_id
                  );
                  message.success("Document removed successfully.");
                  fetchDocumentsForChat(chat.chat_id);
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
    </div>
  ) : null}
</div>
    </>
  );
};

export default ChatContent;
