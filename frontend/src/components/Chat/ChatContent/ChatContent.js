import React, { useEffect, useRef, useState } from "react";
import {
  Card,
  Input,
  Button,
  Upload,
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

const { Option } = Select;
const ChatContent = ({ chat, fetchChats }) => {
  const [messageInput, setMessageInput] = useState("");
  const [chatHistory, setChatHistory] = useState([]);
  const [isRTL, setIsRTL] = useState([]);
  const [llmModels, setLlmModels] = useState([]);
  const [selectedModel, setSelectedModel] = useState("llama3.1");
  const [loading, setLoading] = useState(false);
  const [docLoading, setDocLoading] = useState(false);
  const [documents, setDocuments] = useState([]);
  const chatContainerRef = useRef(null);
  const [llmModel, setLlmModel] = useState("llama3.1");
  const [previewVisible, setPreviewVisible] = useState(false);
  const [previewData, setPreviewData] = useState({
    url: "",
    type: "",
    name: "",
  });
  const [uploadFile, setUploadFile] = useState(null);

  const { Title, Text } = Typography;
  const [loadingStates, setLoadingStates] = useState(false);
  // Fetch chat history and documents
  useEffect(() => {
    fetchChatHistory(chat.chat_id);
    fetchDocumentsForChat(chat.chat_id);
    fetchLlmModels();
  }, [chat?.chat_id]);

  useEffect(() => {
    setLlmModel(selectedModel);
  }, [selectedModel]);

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

      // Update chat history and selected model
      setChatHistory(response.data.messages || []);
      setSelectedModel(response.data.llm_model_name || "llama3.1"); // Default to "llama3.1" if no model is provided
      setIsRTL(response.data.language === "ar" ? true : false);

      // Debugging: Log the fetched model name
    } catch (error) {
      console.error(
        "Failed to fetch chat history:",
        error.response?.data || error.message
      );
    }
  };
  const fetchLlmModels = async (chatId) => {
    try {
      const token = localStorage.getItem("token");
      const response = await api.fetchLlmModels(token);
      setLlmModels(response.data?.models || []);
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

  const extractTitle = (message, maxLength = 30) => {
    if (!message) return "No Title"; // Handle empty messages

    const words = message.split(" "); // Split the message into words
    let title = []; // Array to store the words for the title
    let currentLength = 0; // Track the current character length

    for (const word of words) {
      // Check if adding the next word would exceed the max length
      if (
        currentLength + word.length + (title.length > 0 ? 1 : 0) >
        maxLength
      ) {
        break; // Stop adding words if the limit is exceeded
      }
      title.push(word); // Add the word to the title
      currentLength += word.length + (title.length > 1 ? 1 : 0); // Update the length (add space if not the first word)
    }

    // Join the words into a single string and return
    return title.join(" ");
  };

  const handleMessageSubmit = async (e) => {
    e.preventDefault();
    if (!messageInput.trim()) {
      message.warning("Message cannot be empty.");
      return;
    }
    setLoading(true);

    setChatHistory((prevHistory) => [
      ...prevHistory,
      {
        role: "user",
        content: messageInput,
        timestamp: new Date().toISOString(),
      },
      {
        role: "ai",
        content: "",
        timestamp: new Date().toISOString(),
      },
    ]);

    try {
      const token = localStorage.getItem("token");
      const response = await chatApi.addMessage(token, chat.chat_id, {
        role: "user",
        content: messageInput,
        ...(chatHistory.length <= 0 && { title: extractTitle(messageInput) }),
      });

      chatHistory.length <= 0 && fetchChats();

      setChatHistory((prevHistory) => [
        ...chatHistory,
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
      console.log("response of chat:", response);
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

  const handleFileUpload = async (file, documentType) => {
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
      await chatApi.clearChatHistory(token, chat.chat_id);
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
  const handleModelChange = async (value) => {
    setSelectedModel(value);
    try {
      const token = localStorage.getItem("token");
      await api.saveLlmModel(token, chat.chat_id, value);
      message.success(`Model changed to ${value} successfully!`);
    } catch (error) {
      console.error(
        "Failed to clear chat history:",
        error.response?.data || error.message
      );
      message.error("Failed to clear chat history.");
    }
  };

  const getLogo = () => {
    switch (llmModel) {
      case "ahmgam/acegpt-v2:8b":
        return "acelogo.png";
      case "deepseek-r1:14b":
        return "deepseek.png";
      case "qwen2.5:7b":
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
      setLoadingStates((prev) => ({ ...prev, [docId]: false }));
    } catch (error) {
      console.error(
        "Failed to toggle document status:",
        error.response?.data || error.message
      );
      message.error("Failed to update document status.");
      setLoadingStates((prev) => ({ ...prev, [docId]: false }));
    }
  };

  // Add this new function near other handler functions
  const handlePreviewDocument = async (doc) => {
    try {
      const token = localStorage.getItem("token");
      const response = await documentApi.previewDocument(token, doc.kb_id);
      const fileExt = doc.file_name.split(".").pop().toLowerCase();

      if (["png", "jpg", "jpeg"].includes(fileExt)) {
        const blob = new Blob([response.data], { type: `image/${fileExt}` });
        const imageUrl = URL.createObjectURL(blob);
        setPreviewData({
          url: imageUrl,
          type: fileExt,
          name: doc.name,
        });
      } else if (fileExt === "pdf") {
        const blob = new Blob([response.data], { type: "application/pdf" });
        const pdfUrl = URL.createObjectURL(blob);
        setPreviewData({
          url: pdfUrl,
          type: fileExt,
          name: doc.name,
        });
      } else if (["doc", "docx"].includes(fileExt)) {
        // Convert ArrayBuffer to text
        const decoder = new TextDecoder("utf-8");
        const htmlContent = decoder.decode(response.data);
        setPreviewData({
          url: htmlContent,
          type: fileExt,
          name: doc.name,
          isHtml: true,
        });
      } else {
        setPreviewData({
          url: response.data,
          type: fileExt,
          name: doc.name,
        });
      }

      setPreviewVisible(true);
    } catch (error) {
      console.error("Failed to preview document:", error);
      message.error("Failed to preview document.");
    }
  };

  // Update handleModalClose to only clean up blob URLs for images and PDFs
  const handleModalClose = () => {
    if (["png", "jpg", "jpeg", "pdf"].includes(previewData.type)) {
      URL.revokeObjectURL(previewData.url);
    }
    setPreviewVisible(false);
  };

  const renderPreviewContent = () => {
    const { url, type, name, isHtml } = previewData;

    switch (type) {
      case "pdf":
        return (
          <iframe
            src={url}
            style={{ width: "100%", height: "80vh" }}
            title={name}
            type="application/pdf"
          />
        );
      case "png":
      case "jpg":
      case "jpeg":
        return (
          <img
            src={url}
            style={{ maxWidth: "100%", maxHeight: "80vh" }}
            alt={name}
          />
        );
      case "doc":
      case "docx":
        return (
          <div
            style={{ width: "100%", height: "80vh", overflow: "auto" }}
            dangerouslySetInnerHTML={{ __html: url }}
          />
        );
      default:
        return <div>Unsupported file type</div>;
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

  const handleSummarizeSubmit = async ({ documentId, summaryType }) => {
    setLoading(true);
    setSummarizeModalVisible(false);

    setChatHistory((prevHistory) => [
      ...prevHistory,
      {
        role: "user",
        content: `Give a ${summaryType} of the document`,
        timestamp: new Date().toISOString(),
      },
      {
        role: "ai",
        content: "",
        timestamp: new Date().toISOString(),
      },
    ]);

    try {
      const token = localStorage.getItem("token");
      const response = await chatApi.addMessage(token, chat.chat_id, {
        role: "user",
        content: `Give a ${summaryType} of the document`,
        doc_id: documentId,
      });

      chatHistory.length <= 0 && fetchChats();

      setChatHistory([
        ...chatHistory,
        {
          role: "user",
          content: `Give a ${summaryType} of the document`,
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
      setSummarizeModalVisible(false);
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
                      backgroundColor: getMessageBackground(msg.role),
                      padding: "5px 15px",
                      borderRadius: "16px",
                      maxWidth: "80%",
                      boxShadow: "0 2px 4px rgba(0, 0, 0, 0.1)",
                      wordBreak: "break-word",
                    }}
                  >
                    {/* <strong>
                      {msg.role === "user" ? "You:" : "Assistant:"}
                    </strong>{" "} */}
                    <Spin
                      spinning={msg.role === "ai"}
                      tip="Thinking..."
                      size="large"
                      style={{ marginTop: 16 }}
                    ></Spin>
                    <MarkdownViewer content={msg.content} isRTL={isRTL} />
                  </div>
                </div>
              ))
            )}
          </Card>

          {/* Message Input */}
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
                if (e.shiftKey) {
                  return; // Allow Shift+Enter for new line
                }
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

        {/* Uploaded Documents Section */}

        <div
          className="documentContainer"
          onDragOver={(e) => {
            e.preventDefault();
            e.stopPropagation();
            e.currentTarget.classList.add("drag-over");
          }}
          onDragLeave={(e) => {
            e.preventDefault();
            e.stopPropagation();
            e.currentTarget.classList.remove("drag-over");
          }}
          onDrop={(e) => {
            e.preventDefault();
            e.stopPropagation();
            e.currentTarget.classList.remove("drag-over");

            const files = e.dataTransfer.files;
            if (files && files.length > 0) {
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
                  style={{
                    display: "flex",
                    alignItems: "center",
                    gap: "10px",
                  }}
                >
                  {!loadingStates[doc.kb_id] ? (
                    <Switch
                      checked={!doc.deactivated} // Active means not deactivated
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
                backgroundColor: " #ebf2f9",
              }}
            >
              <Title level={5} style={{ marginTop: 0 }}>
                Select LLM Model
              </Title>
              <div>
                <Select
                  className="select-box"
                  defaultValue={llmModel}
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
                  alt="Qwen Logo"
                  style={{
                    width: "auto",
                    height: "24px",
                  }}
                />
              </div>
            </div>
          </div>
        </div>
      </div>

      <OCRProcessingModal visible={docLoading} />

      <Modal
        title={previewData.name}
        open={previewVisible}
        onCancel={handleModalClose}
        width="80%"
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
