import { Navigate } from "react-router-dom";
import { useAuth } from "../contexts/AuthContext/AuthContext";

const ProtectedRoute = ({ children, user }) => {
    
    console.log('user  =-=-=-=', user)   
    if (!user) {
        return <Navigate to="/login" replace />;
    }
    return children;
};

export default ProtectedRoute;