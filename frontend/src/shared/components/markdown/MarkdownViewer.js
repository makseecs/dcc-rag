import React from "react";
import "./MarkdownViewer.css";
// Helper function to parse Markdown content
const parseMarkdown = (text) => {
  // Split the text into lines
  return text.split("\n").map((line, index) => {
    // Parse bold text (e.g., **bold**)
    let boldRegex = /\*\*(.*?)\*\*/g;
    line = line.replace(boldRegex, "$1");

    // Parse italic text (e.g., *italic* or _italic_)
    let italicRegex = /(\*|_)(.*?)\1/g;
    line = line.replace(italicRegex, "$2");
    // Parse headings (e.g., #, ##, ###)
    if (line.startsWith("### ")) {
      return <h3 key={index}>{line.replace("### ", "")}</h3>;
    }
    if (line.startsWith("## ")) {
      return <h2 key={index}>{line.replace("## ", "")}</h2>;
    }
    if (line.startsWith("# ")) {
      return <h1 key={index}>{line.replace("# ", "")}</h1>;
    }

    // Parse unordered lists (e.g., - or *)
    if (line.startsWith("- ") || line.startsWith("* ")) {
      return <li key={index}>{line.slice(2)}</li>;
    }


    // Parse paragraphs
    if (line.trim() === "") {
      return <br key={index} />; // Handle empty lines as line breaks
    }
    let br = /\*\*(.*?)\*\*/g;
    line = line.replace(br, "<strong>$1</strong>");

    // Parse italic text (e.g., *italic* or _italic_)
    let ir = /(\*|_)(.*?)\1/g;
    line = line.replace(ir, "<em>$2</em>");

    return <p key={index} dangerouslySetInnerHTML={{ __html: line }} />;
  });
};

// Main Markdown Viewer Component
const MarkdownViewer = ({ markdownContent }) => {
  return (
    <div className="markdown-container">{parseMarkdown(markdownContent)}</div>
  );
};

export default MarkdownViewer;
