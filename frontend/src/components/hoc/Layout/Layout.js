import React, { useState } from "react";
import { Layout, Menu } from "antd";
import { UploadOutlined, SettingOutlined } from "@ant-design/icons";
import ChatSession from "../../Chat/ChatSession/ChatSession";
import ChatWindow from "../../Chat/ChatWindow/ChatWindow";
import DocumentUpload from "../../DocumentUpload";
import "../../../styles/App.css";

const { Sider, Content } = Layout;

const AppLayout = ({ children }) => {
  const [selectedChat, setSelectedChat] = useState(null);

  return (
    <Layout style={{ minHeight: "100vh" }}>
      <Sider width={250} className="sider">
        <div className="logo">DCC RAG Chat</div>
        <ChatSession
          selectedChat={selectedChat}
          setSelectedChat={setSelectedChat}
        />
        <DocumentUpload />
        {/* <Menu theme="dark" mode="inline">
          <Menu.Item key="settings" icon={<SettingOutlined />}>
            Advanced Settings
          </Menu.Item>
        </Menu> */}
      </Sider>
      <Layout>
        <Content className="content">
          {selectedChat ? (
            <ChatWindow chatId={selectedChat} />
          ) : (
            <div className="welcome">
              Select or create a chat session to begin.
            </div>
          )}
        </Content>
        <Content className="content">{children}</Content>
      </Layout>
    </Layout>
  );
};

export default AppLayout;
