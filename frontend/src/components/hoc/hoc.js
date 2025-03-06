import React, { useState } from "react";
import { Layout, Menu } from "antd";
import ChatSession from "./components/ChatSession/ChatSession";
import DocumentUpload from "./components/DocumentUpload";
import SettingsModal from "./components/SettingsModal";
import ChatWindow from "./components/ChatWindow/ChatWindow";

const { Sider, Content } = Layout;
function Hoc() {
  return (
    <>
      <Sider width={250} className="sider">
        <div className="logo">DCC RAG Chat</div>
        <ChatSession
          selectedSession={selectedSession}
          setSelectedSession={setSelectedSession}
        />
        {selectedSession && (
          <DocumentUpload selectedSession={selectedSession} />
        )}
        <Menu theme="dark" mode="inline">
          {/* <Menu.Item key="settings" icon={<SettingOutlined />} onClick={() => setSettingsVisible(true)}>
                        Advanced Settings
                    </Menu.Item> */}
        </Menu>
      </Sider>
      <Layout>
        <Content className="content">
          {selectedSession ? (
            <ChatWindow sessionId={selectedSession} />
          ) : (
            <div className="welcome">
              Select or create a chat session to begin.
            </div>
          )}
        </Content>
      </Layout>
      <SettingsModal
        visible={isSettingsVisible}
        onClose={() => setSettingsVisible(false)}
      />
    </>
  );
}

export default Hoc;