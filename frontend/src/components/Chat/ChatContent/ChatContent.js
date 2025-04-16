import React, { useEffect, useRef, useState } from "react";
import {
  Card,
  Input,
  Button,
  List,
  Select,
  Popconfirm,
  message,
  Switch,
  Typography,
  Spin,
} from "antd";
import {
  PaperClipOutlined,
  DeleteOutlined,
  FileTextOutlined,
} from "@ant-design/icons";
import MarkdownViewer from "../../../shared/components/markdown/MarkdownViewer";
import chatApi from "../../../services/chatService";
import documentApi from "../../../services/documentService";
import { Modal } from "antd";
import "./ChatContent.css";
import api from "../../../services/api";
import { OCRProcessingModal } from "../../OcrProcessingModal/OcrProcessingModal";
import SummarizeModal from "../../SummarizeModal/SummarizeModal";
import UploadModal from "../../UploadModal/UploadModal";
import { DocumentLoadingModal } from "../../DocumentLoadingModal/DocumentLoadingModal";

const { Option } = Select;

const ChatContent = ({ chat, fetchChats }) => {
  const [messageInput, setMessageInput] = useState("");
  const [chatHistory, setChatHistory] = useState([]);
  const [isRTL, setIsRTL] = useState(false);
  const [llmModels, setLlmModels] = useState([]);
  const [selectedModel, setSelectedModel] = useState("llama3.1");
  const [loading, setLoading] = useState(false);
  const [docLoading, setDocLoading] = useState(false);
  const [documents, setDocuments] = useState([]);
  const chatContainerRef = useRef(null);
  const [llmModel, setLlmModel] = useState("llama3.1");
  const [previewVisible, setPreviewVisible] = useState(false);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [previewData, setPreviewData] = useState({
    url: "",
    type: "",
    name: "",
    isHtml: false,
  });
  const [uploadFile, setUploadFile] = useState(null);
  const wsRef = useRef(null);
  const { Title, Text } = Typography;
  const [loadingStates, setLoadingStates] = useState({});

  useEffect(() => {
    const token = localStorage.getItem("token");
    if (!token) {
      message.error("Authentication token not found. Please log in.");
      return;
    }

    wsRef.current = new WebSocket(
      `${process.env.REACT_APP_WEBSOCKET_URL}/chat?token=${token}`
    );

    wsRef.current.onopen = () => {
      console.log("WebSocket connection opened");
    };

    wsRef.current.onmessage = (event) => {
      const data = JSON.parse(event.data);
      console.log("Received WebSocket message:", data);

      if (data.error) {
        message.error(data.error);
        setLoading(false);
        return;
      }

      if (data.type === "chunk") {
        setChatHistory((prev) => {
          const lastMsg = prev[prev.length - 1];
          if (lastMsg && lastMsg.role === "ai") {
            return [
              ...prev.slice(0, -1),
              { ...lastMsg, content: lastMsg.content + data.content },
            ];
          }
          return [
            ...prev,
            {
              role: "ai",
              content: data.content,
              timestamp: new Date().toISOString(),
            },
          ];
        });
      } else if (data.type === "final") {
        setChatHistory((prev) => {
          const lastMsg = prev[prev.length - 1];
          if (lastMsg && lastMsg.role === "ai") {
            return [
              ...prev.slice(0, -1),
              {
                ...lastMsg,
                role: "assistant",
                content: data.response,
                timestamp: new Date().toISOString(),
              },
            ];
          }
          return prev;
        });
        setLoading(false);
        if (chatHistory.length <= 1) fetchChats();
      }
    };

    wsRef.current.onerror = (error) => {
      console.error("WebSocket error:", error);
      message.error("WebSocket connection failed.");
      setLoading(false);
    };

    wsRef.current.onclose = (event) => {
      console.log("WebSocket closed:", event.code, event.reason);
    };

    fetchChatHistory(chat.chat_id);
    fetchDocumentsForChat(chat.chat_id);
    fetchLlmModels();

    return () => {
      if (wsRef.current) {
        wsRef.current.close();
      }
    };
  }, [chat?.chat_id]);

  useEffect(() => {
    setLlmModel(selectedModel);
  }, [selectedModel]);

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
      setChatHistory(response.data.messages || []);
      setSelectedModel(response.data.llm_model_name || "llama3.1");
      setIsRTL(response.data.language === "ar");
    } catch (error) {
      console.error("Failed to fetch chat history:", error);
    }
  };

  const fetchLlmModels = async () => {
    try {
      const token = localStorage.getItem("token");
      const response = await api.fetchLlmModels(token);
      setLlmModels(response.data?.models || []);
    } catch (error) {
      console.error("Failed to fetch LLM models:", error);
    }
  };

  const fetchDocumentsForChat = async (chatId) => {
    try {
      const token = localStorage.getItem("token");
      const response = await documentApi.fetchDocumentsForChat(token, chatId);
      setDocuments(response.data);
    } catch (error) {
      console.error("Failed to fetch documents:", error);
      message.error("Failed to fetch documents.");
    }
  };

  const extractTitle = (message, maxLength = 30) => {
    if (!message) return "No Title";
    const words = message.split(" ");
    let title = [];
    let currentLength = 0;
    for (const word of words) {
      if (currentLength + word.length + (title.length > 0 ? 1 : 0) > maxLength)
        break;
      title.push(word);
      currentLength += word.length + (title.length > 1 ? 1 : 0);
    }
    return title.join(" ");
  };

  const handleMessageSubmit = (e) => {
    e.preventDefault();
    if (!messageInput.trim()) {
      message.warning("Message cannot be empty.");
      return;
    }

    setLoading(true);
    const userMessage = {
      role: "user",
      content: messageInput,
      timestamp: new Date().toISOString(),
    };
    setChatHistory((prev) => [
      ...prev,
      userMessage,
      { role: "ai", content: "", timestamp: new Date().toISOString() },
    ]);

    const messageData = {
      chat_id: chat.chat_id,
      role: "user",
      content: messageInput,
      user_id: localStorage.getItem("user_id") || "default_user",
      ...(chatHistory.length <= 0 && { title: extractTitle(messageInput) }),
    };

    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      console.log("Sending message to backend:", messageData);
      wsRef.current.send(JSON.stringify(messageData));
      setMessageInput("");
    } else {
      console.error(
        "WebSocket not open. Current state:",
        wsRef.current?.readyState
      );
      message.error(
        "Cannot send message: WebSocket connection not established."
      );
      setLoading(false);
      setChatHistory((prev) => prev.slice(0, -2));
    }
  };

  const handleFileUpload = async (file, documentType, language) => {
    const formData = new FormData();
    formData.append("file", file);
    try {
      setDocLoading(true);
      const token = localStorage.getItem("token");
      const response = await documentApi.uploadDocument(
        token,
        formData,
        chat.chat_id,
        documentType,
        language
      );
      if (response.status === 200) {
        message.success("Document uploaded successfully!");
      }
      fetchDocumentsForChat(chat.chat_id);
    } catch (error) {
      console.error("Failed to upload document:", error);
      message.error("Failed to upload document.");
    } finally {
      setDocLoading(false);
    }
  };

  const handleClearChatHistory = async () => {
    try {
      const token = localStorage.getItem("token");
      await chatApi.clearChatHistory(token, chat.chat_id);
      setChatHistory([]);
      message.success("Chat history cleared successfully!");
    } catch (error) {
      console.error("Failed to clear chat history:", error);
      message.error("Failed to clear chat history.");
    }
  };

  const handleModelChange = async (value) => {
    setSelectedModel(value);
    try {
      const token = localStorage.getItem("token");
      await api.saveLlmModel(token, chat.chat_id, value);
      message.success(`Model changed to ${value} successfully!`);
    } catch (error) {
      console.error("Failed to change model:", error);
      message.error("Failed to change model.");
    }
  };

  const getLogo = () => {
    switch (llmModel) {
      case "ahmgam/acegpt-v2:8b":
        return "acelogo.png";
      case "deepseek-r1:14b":
        return "deepseek.png";
      case "qwen2.5:14b":
        return "qwen.png";
      case "llama3.1":
        return "llama.png";
      default:
        return "llama.png";
    }
  };

  const handleToggleDeactivate = async (docId, deactivated) => {
    setLoadingStates((prev) => ({ ...prev, [docId]: true }));
    try {
      const token = localStorage.getItem("token");
      await documentApi.deactivateDocument(token, docId, deactivated);
      message.success(
        `Document ${deactivated ? "deactivated" : "activated"} successfully.`
      );
      fetchDocumentsForChat(chat.chat_id);
    } catch (error) {
      console.error("Failed to toggle document status:", error);
      message.error("Failed to update document status.");
    } finally {
      setLoadingStates((prev) => ({ ...prev, [docId]: false }));
    }
  };

  const handlePreviewDocument = async (doc) => {
    setPreviewLoading(true);
    try {
      const token = localStorage.getItem("token");
      const response = await documentApi.previewDocument(token, doc.kb_id);
      const fileExt = doc.file_name.split(".").pop().toLowerCase();
      let preview = {};

      if (["png", "jpg", "jpeg"].includes(fileExt)) {
        const blob = new Blob([response.data], { type: `image/${fileExt}` });
        preview = {
          url: URL.createObjectURL(blob),
          type: fileExt,
          name: doc.name,
          isHtml: false,
        };
      } else if (fileExt === "pdf") {
        const blob = new Blob([response.data], { type: "application/pdf" });
        preview = {
          url: URL.createObjectURL(blob),
          type: fileExt,
          name: doc.name,
          isHtml: false,
        };
      } else if (["doc", "docx"].includes(fileExt)) {
        const decoder = new TextDecoder("utf-8");
        const htmlContent = decoder.decode(response.data);
        preview = {
          url: htmlContent,
          type: fileExt,
          name: doc.name,
          isHtml: true,
        };
      } else {
        preview = { url: response.data, type: fileExt, name: doc.name, isHtml: false };
      }

      setPreviewData(preview);
      setPreviewVisible(true);
    } catch (error) {
      console.error("Failed to preview document:", error);
      message.error("Failed to preview document.");
    } finally {
      setPreviewLoading(false);
    }
  };

  const handleModalClose = () => {
    if (["png", "jpg", "jpeg", "pdf"].includes(previewData.type)) {
      URL.revokeObjectURL(previewData.url);
    }
    setPreviewVisible(false);
    setPreviewData({ url: "", type: "", name: "", isHtml: false });
  };

  const renderPreviewContent = () => {
    const { url, type, name, isHtml } = previewData;
    if (previewLoading) return <Spin tip="Loading preview..." />;

    switch (type) {
      case "pdf":
        return (
          <iframe
            src={url}
            title={name}
            style={{
              width: "100%",
              height: "60vh",
              border: "none",
            }}
          />
        );
      case "png":
      case "jpg":
      case "jpeg":
        return (
          <img
            src={url}
            alt={name}
            style={{
              maxWidth: "100%",
              maxHeight: "60vh",
              objectFit: "contain",
              display: "block",
              margin: "0 auto",
            }}
          />
        );
      case "doc":
      case "docx":
        return (
          <div
            className="doc-preview-container"
            style={{
              width: "100%",
              maxHeight: "60vh",
              overflowY: "auto",
              padding: "15px",
              background: "#fff",
              border: "1px solid #e8e8e8",
              boxSizing: "border-box",
              direction: isRTL ? "rtl" : "ltr", // Handle RTL for Arabic documents
            }}
            dangerouslySetInnerHTML={{ __html: url }}
          />
        );
      default:
        return <div>Unsupported file type: {type}</div>;
    }
  };

  const getMessageBackground = (role) => {
    switch (role) {
      case "user":
        return "#d1e7fd";
      case "assistant":
        return "#f5f5f5";
      case "ai":
        return "#f5f5f5";
      default:
        return "#f5f5f5";
    }
  };

  const [summarizeModalVisible, setSummarizeModalVisible] = useState(false);

  const handleSummarizeSubmit = (e) => {
    const { documentId, summaryType } = e;
    setLoading(true);
    setSummarizeModalVisible(false);

    setChatHistory((prev) => [
      ...prev,
      {
        role: "user",
        content: `Give a ${summaryType} of the document`,
        timestamp: new Date().toISOString(),
      },
      { role: "ai", content: "", timestamp: new Date().toISOString() },
    ]);

    const messageData = {
      chat_id: chat.chat_id,
      role: "user",
      content: `Give a ${summaryType} of the document`,
      user_id: localStorage.getItem("user_id") || "default_user",
      doc_id: documentId,
    };

    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      console.log("Sending summarize request:", messageData);
      wsRef.current.send(JSON.stringify(messageData));
    } else {
      console.error(
        "WebSocket not open for summarize request:",
        wsRef.current?.readyState
      );
      message.error(
        "Cannot send summarize request: WebSocket connection not established."
      );
      setLoading(false);
      setChatHistory((prev) => prev.slice(0, -2));
    }
  };

  const [uploadModalVisible, setUploadModalVisible] = useState(false);

  return (
    <>
      <div className="chatHeaderContainer">
        <div
          style={{
            fontWeight: "500",
            marginBottom: "20px",
            fontSize: "1.5rem",
            textTransform: "capitalize",
          }}
        >
          Chat: {chat.title || "Untitled Chat"}
        </div>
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
                      backgroundColor: getMessageBackground(msg.role),
                      padding: "5px 15px",
                      borderRadius: "16px",
                      minWidth: "200px",
                      maxWidth: "80%",
                      boxShadow: "0 2px 4px rgba(0, 0, 0, 0.1)",
                      wordBreak: "break-word",
                    }}
                  >
                    <Spin
                      spinning={msg.role === "ai" && loading}
                      tip="Thinking..."
                    >
                      <MarkdownViewer content={msg.content} isRTL={isRTL} />
                    </Spin>
                  </div>
                </div>
              ))
            )}
          </Card>

          <form
            onSubmit={handleMessageSubmit}
            style={{
              display: "flex",
              gap: "10px",
              alignItems: "center",
              padding: "10px",
              background: "white",
              borderRadius: "20px",
              boxShadow: "0 2px 8px rgba(0, 0, 0, 0.1)",
            }}
          >
            <Button
              type="text"
              icon={<PaperClipOutlined />}
              onClick={() => setUploadModalVisible(true)}
              style={{
                border: "none",
                background: "transparent",
                padding: "4px 8px",
                display: "flex",
                alignItems: "center",
                fontSize: "20px",
              }}
            >
              +
            </Button>
            <Input.TextArea
              value={messageInput}
              onChange={(e) => setMessageInput(e.target.value)}
              placeholder="Ask anything"
              autoSize={{ minRows: 1, maxRows: 4 }}
              style={{
                border: "none",
                padding: "8px",
                flex: 1,
                boxShadow: "none",
                resize: "none",
              }}
              onPressEnter={(e) => {
                if (e.shiftKey) return;
                e.preventDefault();
                handleMessageSubmit(e);
              }}
            />
            <Button
              type="primary"
              htmlType="submit"
              loading={loading}
              style={{
                borderRadius: "50%",
                width: "32px",
                height: "32px",
                padding: 0,
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                minWidth: "unset",
              }}
            >
              {!loading && `→`}
            </Button>
          </form>
        </div>

        <div
          className="documentContainer"
          onDragOver={(e) => {
            e.preventDefault();
            e.currentTarget.classList.add("drag-over");
          }}
          onDragLeave={(e) => {
            e.preventDefault();
            e.currentTarget.classList.remove("drag-over");
          }}
          onDrop={(e) => {
            e.preventDefault();
            e.currentTarget.classList.remove("drag-over");
            const files = e.dataTransfer.files;
            if (files.length > 0) {
              setUploadModalVisible(true);
              setUploadFile(files[0]);
            }
          }}
        >
          <List
            style={{ padding: 0 }}
            header={
              <div
                className="documentTitle"
                style={{
                  display: "flex",
                  justifyContent: "space-around",
                  alignItems: "center",
                }}
              >
                Uploaded Documents
                {documents.length > 0 && (
                  <Button
                    variant="outlined"
                    type="icon"
                    color="secondary"
                    icon={<FileTextOutlined />}
                    onClick={() => setSummarizeModalVisible(true)}
                  >
                    Summarize
                  </Button>
                )}
              </div>
            }
            dataSource={documents}
            renderItem={(doc) => (
              <List.Item
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  padding: "10px",
                }}
              >
                <div style={{ display: "flex" }}>
                  <div
                    style={{
                      marginLeft: "10px",
                      cursor: "pointer",
                      color: "#1890ff",
                      textDecoration: "underline",
                      flex: 2,
                    }}
                    onClick={() => handlePreviewDocument(doc)}
                  >
                    {doc.name}
                  </div>
                </div>
                <div
                  style={{ display: "flex", alignItems: "center", gap: "10px" }}
                >
                  {!loadingStates[doc.kb_id] ? (
                    <Switch
                      checked={!doc.deactivated}
                      onChange={(checked) =>
                        handleToggleDeactivate(doc.kb_id, !checked)
                      }
                      size="small"
                    />
                  ) : (
                    <Spin
                      spinning={true}
                      tip="Deactivating..."
                      size="medium"
                      style={{ width: 44 }}
                    />
                  )}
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
                    <Button
                      type="icon"
                      style={{ paddingLeft: "5px", paddingRight: "5px" }}
                    >
                      <DeleteOutlined
                        className="trash-icon"
                        style={{ color: "#ff4d4f" }}
                      />
                    </Button>
                  </Popconfirm>
                </div>
              </List.Item>
            )}
          />
          <div>
            <Text
              style={{
                display: "flex",
                justifyContent: "center",
                marginBottom: "10px",
                color: "darkgray",
              }}
            >
              Drag and drop file here to upload
            </Text>
            <div
              style={{
                display: "flex",
                flexDirection: "column",
                alignItems: "center",
                justifyContent: "center",
                padding: "16px",
                borderTop: "1px solid #eee",
                gap: "8px",
                border: "1px solid #aed1ff",
                borderRadius: "0 0 10px 10px",
                backgroundColor: "#ebf2f9",
              }}
            >
              <Title level={5} style={{ marginTop: 0 }}>
                Select LLM Model
              </Title>
              <div>
                <Select
                  className="select-box"
                  value={llmModel}
                  onChange={handleModelChange}
                  style={{ position: "relative", top: 0 }}
                >
                  {llmModels.map((option) => (
                    <Option key={option} value={option}>
                      {option}
                    </Option>
                  ))}
                </Select>
                <img
                  src={`/images/${getLogo()}`}
                  alt="Model Logo"
                  style={{ width: "auto", height: "24px" }}
                />
              </div>
            </div>
          </div>
        </div>
      </div>

      <OCRProcessingModal visible={docLoading} />
      <DocumentLoadingModal visible={previewLoading} />
      <Modal
        title={previewData.name}
        open={previewVisible}
        onCancel={handleModalClose}
        width="80%"
        style={{
          top: 20,
          maxWidth: "1000px",
          zIndex: 1000,
          position: "fixed", // Ensure modal doesn’t affect parent layout
        }}
        bodyStyle={{
          padding: "15px",
          maxHeight: "calc(100vh - 200px)",
          overflowY: "auto",
          background: "#fff",
        }}
        wrapClassName="preview-modal" // Add a custom class for styling
        footer={null}
      >
        {renderPreviewContent()}
      </Modal>
      <SummarizeModal
        visible={summarizeModalVisible}
        onClose={() => setSummarizeModalVisible(false)}
        documents={documents}
        onSubmit={handleSummarizeSubmit}
      />
      <UploadModal
        visible={uploadModalVisible}
        onClose={() => setUploadModalVisible(false)}
        onUpload={handleFileUpload}
        selectedFile={uploadFile}
      />
    </>
  );
};

export default ChatContent;